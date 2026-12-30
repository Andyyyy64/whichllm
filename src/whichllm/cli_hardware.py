"""CLI validation, filtering, and hardware override helpers."""

from __future__ import annotations

import math
import re
import shutil

import typer
from rich.markup import escape

from whichllm.cli_shared import console
from whichllm.constants import _GiB
from whichllm.hardware.types import HardwareInfo


_MEMORY_RE = re.compile(
    r"^(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>gib|gb|g|mib|mb|m)?$",
    re.IGNORECASE,
)


def _parse_memory_amount(
    value: str, *, option_name: str, total_bytes: int | None = None
) -> int:
    """Parse memory CLI values. Bare numbers are treated as GiB."""
    raw = value.strip()
    if not raw:
        console.print(f"[red]Error:[/] {option_name} cannot be empty.")
        raise typer.Exit(code=1)

    if raw.endswith("%"):
        if total_bytes is None:
            console.print(f"[red]Error:[/] {option_name} percentage needs a base size.")
            raise typer.Exit(code=1)
        try:
            pct = float(raw[:-1])
        except ValueError:
            console.print(f"[red]Error:[/] Invalid {option_name}: {value!r}.")
            raise typer.Exit(code=1)
        if pct < 0:
            console.print(f"[red]Error:[/] {option_name} must be non-negative.")
            raise typer.Exit(code=1)
        return _finite_memory_bytes(total_bytes * pct / 100.0, option_name)

    match = _MEMORY_RE.match(raw)
    if not match:
        console.print(
            f"[red]Error:[/] Invalid {option_name}: {value!r}. "
            "Use values like 1.5GB, 512MB, 10%, or 8."
        )
        raise typer.Exit(code=1)

    number = float(match.group("number"))
    unit = (match.group("unit") or "gb").lower()
    if number < 0:
        console.print(f"[red]Error:[/] {option_name} must be non-negative.")
        raise typer.Exit(code=1)

    if unit in {"gib", "gb", "g"}:
        return _finite_memory_bytes(number * _GiB, option_name)
    return _finite_memory_bytes(number * 1024**2, option_name)


def _finite_memory_bytes(value: float, option_name: str) -> int:
    if not math.isfinite(value):
        console.print(f"[red]Error:[/] {option_name} must be a finite memory amount.")
        raise typer.Exit(code=1)
    return int(value)


def _auto_vram_headroom(vram_bytes: int) -> int:
    """Default runtime headroom so near-edge fits do not over-promise."""
    if vram_bytes <= 0:
        return 0
    return int(max(512 * 1024**2, min(vram_bytes * 0.05, 2 * _GiB)))


def _parse_vram_headroom(value: str, vram_bytes: int) -> int:
    mode = value.strip().lower()
    if mode == "auto":
        return _auto_vram_headroom(vram_bytes)
    if mode in {"none", "off", "0"}:
        return 0
    return _parse_memory_amount(
        value,
        option_name="--vram-headroom",
        total_bytes=vram_bytes,
    )


def _apply_memory_budgets(
    hardware: HardwareInfo,
    *,
    vram_headroom: str,
    ram_budget: str | None,
) -> HardwareInfo:
    """Apply user-facing memory budgets without mutating detected raw sizes."""
    headroom_mode = vram_headroom.strip().lower()
    if not hardware.gpus and headroom_mode not in {"auto", "none", "off", "0"}:
        _parse_memory_amount(
            vram_headroom,
            option_name="--vram-headroom",
            total_bytes=_GiB,
        )

    reserved_values: list[int] = []
    for gpu in hardware.gpus:
        reserved = _parse_vram_headroom(vram_headroom, gpu.vram_bytes)
        gpu.usable_vram_bytes = max(0, gpu.vram_bytes - reserved)
        if reserved > 0:
            reserved_values.append(reserved)

    for gpu in hardware.gpus:
        if gpu.unified_memory_bytes and gpu.vram_bytes < gpu.unified_memory_bytes:
            hardware.budget_notes.append(
                f"{gpu.name}: Metal lets the GPU use "
                f"{_format_budget_bytes(gpu.vram_bytes)} of "
                f"{_format_budget_bytes(gpu.unified_memory_bytes)} by default; "
                "raise it with `sudo sysctl iogpu.wired_limit_mb=<MB>`"
            )

    if reserved_values:
        unique_reserved = sorted(set(reserved_values))
        if len(unique_reserved) == 1:
            note = f"VRAM headroom: {_format_budget_bytes(unique_reserved[0])} reserved per GPU"
        else:
            note = "VRAM headroom: auto reserve applied per GPU"
        hardware.budget_notes.append(note)

    if ram_budget:
        mode = ram_budget.strip().lower()
        if mode == "available":
            from whichllm.hardware.memory import detect_available_ram_bytes

            hardware.ram_budget_bytes = detect_available_ram_bytes()
            hardware.budget_notes.append(
                f"RAM budget: current available {_format_budget_bytes(hardware.ram_budget_bytes)}"
            )
        elif mode not in {"auto", "none", "off"}:
            hardware.ram_budget_bytes = _parse_memory_amount(
                ram_budget, option_name="--ram-budget", total_bytes=hardware.ram_bytes
            )
            hardware.budget_notes.append(
                f"RAM budget: {_format_budget_bytes(hardware.ram_budget_bytes)}"
            )
    return hardware


def _format_budget_bytes(value: int) -> str:
    if value >= _GiB:
        return f"{value / _GiB:.1f} GB"
    if value >= 1024**2:
        return f"{value / 1024**2:.0f} MB"
    return f"{value / 1024:.0f} KB"


def _apply_gpu_overrides(
    hardware: HardwareInfo,
    cpu_only: bool,
    gpu: list[str] | None,
    vram: float | None,
    bandwidth: float | None = None,
    gpu_index: int | None = None,
) -> HardwareInfo:
    """Replace hardware.gpus based on CLI flags."""
    if cpu_only:
        hardware.gpus = []
    elif gpu:
        from whichllm.hardware.gpu_simulator import create_synthetic_gpus

        try:
            hardware.gpus = create_synthetic_gpus(gpu, vram)
        except ValueError as e:
            console.print(f"[red]Error:[/] {e}")
            raise typer.Exit(code=1)
        # A simulated Mac is a Mac: Metal and the macOS builds apply, not the
        # host's OS.
        if all(g.vendor == "apple" for g in hardware.gpus):
            hardware.os = "darwin"
        if bandwidth is not None:
            if len(hardware.gpus) != 1:
                console.print(
                    "[red]Error:[/] --bandwidth currently supports exactly one "
                    "simulated GPU."
                )
                raise typer.Exit(code=1)
            hardware.gpus[0].memory_bandwidth_gbps = bandwidth
    elif vram is not None or bandwidth is not None:
        if not hardware.gpus:
            console.print(
                "[red]Error:[/] --vram/--bandwidth requires a detected GPU or --gpu."
            )
            raise typer.Exit(code=1)
        if gpu_index is None:
            if len(hardware.gpus) > 1:
                console.print(
                    "[red]Error:[/] --gpu-index is required when overriding "
                    "detected hardware with multiple GPUs."
                )
                raise typer.Exit(code=1)
            target_gpu = hardware.gpus[0]
        else:
            if gpu_index >= len(hardware.gpus):
                console.print(
                    f"[red]Error:[/] --gpu-index {gpu_index} is out of range "
                    f"for {len(hardware.gpus)} detected GPU(s)."
                )
                raise typer.Exit(code=1)
            target_gpu = hardware.gpus[gpu_index]

        if vram is not None:
            # On a detected Mac, --vram states the GPU's limit directly (for
            # example after raising iogpu.wired_limit_mb).
            vram_bytes = int(vram * _GiB)
            if target_gpu.shared_memory and target_gpu.gtt_bytes > 0:
                # The carve-out is fixed in the BIOS, so the rest is GTT.
                carve_out = target_gpu.vram_bytes - target_gpu.gtt_bytes
                target_gpu.gtt_bytes = max(0, vram_bytes - carve_out)
            target_gpu.vram_bytes = vram_bytes
            target_gpu.usable_vram_bytes = None
            target_gpu.vram_overridden = True
            target_gpu.unified_memory_bytes = None
        if bandwidth is not None:
            target_gpu.memory_bandwidth_gbps = bandwidth
    return hardware


def _apply_ram_bandwidth(
    hardware: HardwareInfo,
    ram_bandwidth: float | None,
    *,
    gpu_bandwidth_set: bool = False,
) -> HardwareInfo:
    """Apply --ram-bandwidth and keep unified memory consistent.

    An iGPU or unified-memory GPU reads from system RAM, so the flag sets its
    bandwidth too unless --bandwidth was given for it. Without the flag, an
    Apple GPU (detected or simulated) defines the RAM bandwidth.
    """
    if ram_bandwidth is not None:
        hardware.ram_bandwidth_gbps = ram_bandwidth
        hardware.ram_bandwidth_source = "override"
        hardware.ram_bandwidth_detail = None
        if not gpu_bandwidth_set:
            for gpu in hardware.gpus:
                if gpu.shared_memory or gpu.vendor == "apple":
                    gpu.memory_bandwidth_gbps = ram_bandwidth
            discrete = [
                g for g in hardware.gpus if not (g.shared_memory or g.vendor == "apple")
            ]
            if discrete:
                # Before 0.6 the flag also set a discrete GPU's bandwidth.
                hardware.budget_notes.append(
                    "--ram-bandwidth sets system RAM bandwidth (CPU-side reads); "
                    f"{discrete[0].name} keeps its VRAM bandwidth. Use "
                    "--bandwidth to change that."
                )
        return hardware

    from whichllm.hardware.ram_bandwidth import unified_bandwidth

    unified = unified_bandwidth([g for g in hardware.gpus if g.vendor == "apple"])
    if unified is not None:
        hardware.ram_bandwidth_gbps = unified.gbps
        hardware.ram_bandwidth_source = unified.source
        hardware.ram_bandwidth_detail = unified.detail
    return hardware


def _apply_disk_options(
    hardware: HardwareInfo,
    *,
    ignore_disk: bool = False,
    disk_path: str | None = None,
) -> HardwareInfo:
    """Re-measure free space on --disk-path, or drop the check for --ignore-disk.

    A zero disk_free_bytes makes the fit checks skip the disk test while the
    RAM and VRAM checks still run.
    """
    if ignore_disk:
        hardware.disk_free_bytes = 0
        hardware.disk_ignored = True
        hardware.disk_path = None
        return hardware
    if disk_path:
        # Measured directly rather than through detect_disk_free_bytes(), which
        # cannot tell an unreadable volume from one with no space: it returns 0
        # for both, and 0 is the value that switches the fit check off.
        try:
            free = shutil.disk_usage(disk_path).free
        except OSError:
            console.print(
                "[red]Error:[/] Could not read free space at "
                + escape(f"'{disk_path}'.")
            )
            raise typer.Exit(code=1)
        if free == 0:
            console.print(
                "[red]Error:[/] No free space left at "
                + escape(f"'{disk_path}'; nothing fits on a full volume.")
            )
            raise typer.Exit(code=1)
        hardware.disk_free_bytes = free
        hardware.disk_path = disk_path
    return hardware


def _auto_min_params_for_profile(hardware: HardwareInfo, profile: str) -> float | None:
    """Pick automatic min-params threshold for strongest general ranking.

    The threshold rises with VRAM so a 24GB GPU is steered away from 3-4B
    toys, but tiny GPUs (4-8GB) still see full-GPU options instead of being
    forced into 7B+ partial-offload-only results.
    """
    if profile != "general":
        return None
    if not hardware.gpus:
        return 2.0  # CPU-only: tiny is the only practical choice
    from whichllm.hardware.memory import effective_usable_ram

    usable_ram = effective_usable_ram(hardware.ram_bytes, hardware.ram_budget_bytes)
    best_vram_gb = max(
        (
            usable_ram
            if g.shared_memory
            and (g.vram_bytes == 0 or hardware.ram_budget_bytes is not None)
            else (
                g.usable_vram_bytes if g.usable_vram_bytes is not None else g.vram_bytes
            )
        )
        for g in hardware.gpus
    ) / (1024**3)
    if best_vram_gb >= 30:
        return 12.0
    if best_vram_gb >= 20:
        return 10.0
    if best_vram_gb >= 12:
        return 8.0
    if best_vram_gb >= 8:
        return 5.0
    if best_vram_gb >= 5:
        return 3.0
    return 2.0
