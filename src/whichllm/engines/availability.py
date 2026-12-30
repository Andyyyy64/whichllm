"""Which engines run on this machine, and through which accelerator."""

from __future__ import annotations

from dataclasses import dataclass, replace

from whichllm.engines.cards import EngineCard, Platform
from whichllm.hardware.types import GPUInfo, HardwareInfo

_OS_NAMES = {"linux": "Linux", "windows": "Windows", "darwin": "macOS"}

# Accelerators a GPU vendor can use, best first. Vulkan is the cross-vendor
# fallback; the CPU always works.
_VENDOR_ACCELS = {
    "nvidia": ("cuda", "vulkan"),
    "amd": ("rocm", "vulkan"),
    "intel": ("sycl", "vulkan"),
    "apple": ("metal",),
}


@dataclass(frozen=True)
class Availability:
    card: EngineCard
    platform: Platform | None  # the best way it runs here; None when it does not
    reason: str | None = None  # why it does not run, or why it fell back

    @property
    def runs(self) -> bool:
        return self.platform is not None


def _main_gpu(hardware: HardwareInfo) -> GPUInfo | None:
    if not hardware.gpus:
        return None
    return max(hardware.gpus, key=lambda gpu: gpu.vram_bytes)


def _capability(capability: tuple[int, int]) -> str:
    return f"{capability[0]}.{capability[1]}"


def _blocker(
    platform: Platform, hardware: HardwareInfo, gpu: GPUInfo | None
) -> str | None:
    """Why this platform entry does not fit the machine, or None when it does."""
    if platform.requires_avx2 and not hardware.has_avx2:
        return "needs a CPU with AVX2"
    needed = platform.min_compute_capability
    if needed is not None and gpu is not None:
        if gpu.compute_capability is None:
            return f"needs CUDA compute capability {_capability(needed)}, unknown here"
        if gpu.compute_capability < needed:
            return (
                f"needs CUDA compute capability {_capability(needed)}, this GPU "
                f"is {_capability(gpu.compute_capability)}"
            )
    return None


def availability(
    card: EngineCard, hardware: HardwareInfo, *, wsl: bool = False
) -> Availability:
    """The best accelerator the engine can use here, or why it cannot run.

    ``wsl`` says the machine is Linux under WSL, which some engines refuse.
    """
    on_os = [p for p in card.platforms if hardware.os in p.os]
    if not on_os:
        return Availability(card, None, f"no {_OS_NAMES[hardware.os]} build")
    if wsl and not card.runs_in_wsl:
        return Availability(card, None, "does not run under WSL")
    gpu = _main_gpu(hardware)
    wanted = list(_VENDOR_ACCELS.get(gpu.vendor, ())) if gpu else []
    best = wanted[0] if wanted else None
    blocked: list[str] = []
    for accel in [*wanted, "cpu"]:
        for platform in on_os:
            if platform.accel != accel:
                continue
            problem = _blocker(platform, hardware, gpu if accel == "cuda" else None)
            if problem is None:
                # Falling back from the GPU's own accelerator is worth saying,
                # with what kept it out.
                reason = None
                if best is not None and accel != best:
                    reason = blocked[0] if blocked else f"no {best} build"
                return Availability(card, platform, reason)
            blocked.append(problem)
    reason = blocked[0] if blocked else "no build for this hardware"
    return Availability(card, None, reason)


def listing_availability(
    card: EngineCard, hardware: HardwareInfo, *, wsl: bool = False
) -> Availability:
    """A runner can use another GPU if the largest one lacks its accelerator.

    Only the engine inventory asks this question. Leave existing model and
    pack placement eligibility unchanged rather than assuming the smaller
    GPU has enough memory for a particular model.
    """
    row = availability(card, hardware, wsl=wsl)
    if card.kind != "runner" or len(hardware.gpus) < 2:
        return row

    def preference(result: Availability) -> int:
        if result.platform is None:
            return 0
        return {"cpu": 1, "vulkan": 2}.get(result.platform.accel, 3)

    # Prefer a native GPU accelerator to Vulkan or CPU. Among equally suitable
    # GPUs, keep the largest, just as availability() already does.
    gpus = sorted(hardware.gpus, key=lambda gpu: gpu.vram_bytes, reverse=True)
    for gpu in gpus[1:]:
        if preference(row) == 3:
            break
        candidate = availability(card, replace(hardware, gpus=[gpu]), wsl=wsl)
        if preference(candidate) > preference(row):
            reason = f"can use {gpu.name}"
            if candidate.reason:
                reason += f"; {candidate.reason}"
            row = replace(candidate, reason=reason)
    return row


def runs_format(card: EngineCard, weights: str, hardware: HardwareInfo) -> bool:
    """Whether this machine's GPU is new enough for the engine to serve this
    format of Hugging Face weights. Only NVIDIA GPUs have such a minimum."""
    needed = dict(card.format_min_compute_capability).get(weights)
    gpu = _main_gpu(hardware)
    if needed is None or gpu is None or gpu.vendor != "nvidia":
        return True
    return gpu.compute_capability is not None and gpu.compute_capability >= needed


__all__ = ["Availability", "availability", "runs_format"]
