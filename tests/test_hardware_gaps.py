"""AMD APU shared memory (GTT) and GPU simulation memory variants."""

from __future__ import annotations

import pytest

import whichllm.hardware.amd as amd
import whichllm.hardware.detector as detector
from whichllm.engine.compatibility import check_compatibility
from whichllm.hardware.gpu_db import resolve_detected_bandwidth
from whichllm.hardware.gpu_simulator import create_synthetic_gpu
from whichllm.hardware.ram_bandwidth import RamBandwidth
from whichllm.hardware.types import GPUInfo
from whichllm.models.types import GGUFVariant, ModelInfo

_GiB = 1024**3


def _amd_card(root, device_id: str, vram: int, gtt: int) -> None:
    card = root / "card0" / "device"
    card.mkdir(parents=True)
    (card / "vendor").write_text("0x1002\n")
    (card / "device").write_text(f"{device_id}\n")
    (card / "mem_info_vram_total").write_text(str(vram))
    (card / "mem_info_gtt_total").write_text(str(gtt))


def test_apu_gpu_memory_is_carve_out_plus_gtt(tmp_path):
    _amd_card(tmp_path, "0x1586", 512 * 1024**2, 64 * _GiB)
    (gpu,) = amd._detect_from_sysfs(tmp_path)
    assert gpu.shared_memory
    assert gpu.vram_bytes == 512 * 1024**2 + 64 * _GiB
    assert gpu.gtt_bytes == 64 * _GiB


def test_discrete_gpu_ignores_gtt(tmp_path):
    _amd_card(tmp_path, "0x744c", 24 * _GiB, 32 * _GiB)  # RX 7900 XTX
    (gpu,) = amd._detect_from_sysfs(tmp_path)
    assert not gpu.shared_memory
    assert gpu.vram_bytes == 24 * _GiB


def test_apu_named_by_lspci_gets_carve_out_plus_gtt(monkeypatch, tmp_path):
    """sysfs names only the devices in AMD_PCI_DEVICE_NAMES, so every other
    APU is "AMD Graphics" there and gets its name from lspci."""
    _amd_card(tmp_path, "0x150e", 512 * 1024**2, 15 * _GiB)
    sysfs = amd._detect_from_sysfs
    monkeypatch.setattr(amd, "_detect_from_sysfs", lambda: sysfs(tmp_path))
    monkeypatch.setattr(
        amd, "_detect_from_lspci", lambda: ["Strix [Radeon 880M / 890M] [150e]"]
    )

    (gpu,) = amd._detect_amd_gpus_fallback()

    assert gpu.name == "Strix [Radeon 880M / 890M] [150e]"
    assert gpu.shared_memory
    assert gpu.vram_bytes == 512 * 1024**2 + 15 * _GiB


def _detect_with(monkeypatch, nvidia: list[GPUInfo], amd_gpus: list[GPUInfo]):
    monkeypatch.setattr(detector.platform, "system", lambda: "Linux")
    monkeypatch.setattr(detector, "detect_nvidia_gpus", lambda: nvidia)
    monkeypatch.setattr(detector, "detect_amd_gpus", lambda: amd_gpus)
    monkeypatch.setattr(detector, "detect_intel_gpus", lambda: [])
    monkeypatch.setattr(detector, "detect_apple_gpu_linux", lambda: [])
    monkeypatch.setattr(detector, "detect_cpu_name", lambda: "AMD Ryzen 7 8845HS")
    monkeypatch.setattr(detector, "detect_cpu_cores", lambda: 8)
    monkeypatch.setattr(detector, "detect_avx_support", lambda: (True, True))
    monkeypatch.setattr(detector, "detect_ram_bytes", lambda: 32 * _GiB)
    monkeypatch.setattr(detector, "detect_available_ram_bytes", lambda: 24 * _GiB)
    monkeypatch.setattr(detector, "detect_disk_free_bytes", lambda: 500 * _GiB)
    monkeypatch.setattr(
        detector,
        "detect_ram_bandwidth",
        lambda *_: RamBandwidth(gbps=83.2, source="detected"),
    )
    monkeypatch.setattr(detector, "_is_wsl", lambda: False)
    return detector.detect_hardware()


def _rtx_4060_laptop() -> GPUInfo:
    return GPUInfo(
        name="NVIDIA GeForce RTX 4060 Laptop GPU",
        vendor="nvidia",
        vram_bytes=8 * _GiB,
        compute_capability=(8, 9),
        memory_bandwidth_gbps=272.0,
    )


def _radeon_780m(carve_out: int = 512 * 1024**2) -> GPUInfo:
    return amd._make_gpu(
        "Phoenix1 [Radeon 740M / 760M / 780M Graphics]",
        vram_bytes=carve_out,
        gtt_bytes=15 * _GiB,
    )


def test_apu_beside_a_dedicated_card_does_not_take_the_fit_over(monkeypatch):
    """With its GTT the APU holds more than the laptop's RTX 4060, and the
    largest pool was the one every model was placed and timed on."""
    hardware = _detect_with(monkeypatch, [_rtx_4060_laptop()], [_radeon_780m()])

    card, apu = hardware.gpus
    assert apu.shared_memory and apu.vram_bytes == 0
    model = ModelInfo(
        id="org/model-7B",
        family_id="model",
        name="model-7B",
        parameter_count=7 * 10**9,
    )
    variant = GGUFVariant(
        filename="model-7B.Q4_K_M.gguf", quant_type="Q4_K_M", file_size_bytes=4 * _GiB
    )
    result = check_compatibility(model, variant, hardware)
    assert result.fit_type == "full_gpu"
    assert result.vram_available_bytes == card.vram_bytes
    assert not any("not pooled" in warning for warning in result.warnings)


def test_apu_alone_keeps_its_gtt(monkeypatch):
    hardware = _detect_with(monkeypatch, [], [_radeon_780m()])

    (apu,) = hardware.gpus
    assert apu.vram_bytes == 512 * 1024**2 + 15 * _GiB


def test_apu_with_a_real_carve_out_stays_beside_a_dedicated_card(monkeypatch):
    strix_halo = _radeon_780m(carve_out=64 * _GiB)
    hardware = _detect_with(monkeypatch, [_rtx_4060_laptop()], [strix_halo])

    assert hardware.gpus[1].vram_bytes == 64 * _GiB + 15 * _GiB


@pytest.mark.parametrize("carve_out_gb", [2, 4])
def test_apu_with_a_raised_carve_out_still_gives_way_to_a_larger_card(
    monkeypatch, carve_out_gb
):
    """A carve-out raised in the BIOS is still smaller than the RTX 4060's
    8 GB, and with its GTT the APU would be a 17 or 19 GB GPU."""
    apu = _radeon_780m(carve_out=carve_out_gb * _GiB)
    hardware = _detect_with(monkeypatch, [_rtx_4060_laptop()], [apu])

    assert hardware.gpus[1].vram_bytes == 0


def _strix_halo() -> GPUInfo:
    return amd._make_gpu(
        "Strix Halo [Radeon Graphics]",
        vram_bytes=512 * 1024**2,
        gtt_bytes=63 * _GiB,
    )


def _nvidia_card(name: str, vram_gb: int) -> GPUInfo:
    return GPUInfo(
        name=name,
        vendor="nvidia",
        vram_bytes=vram_gb * _GiB,
        memory_bandwidth_gbps=resolve_detected_bandwidth(name, vram_gb * _GiB),
    )


def test_strix_halo_keeps_the_fit_beside_a_slower_card(monkeypatch):
    """A GT 1030 has 2 GB of memory slower than Strix Halo's own."""
    gt_1030 = _nvidia_card("NVIDIA GeForce GT 1030", 2)
    hardware = _detect_with(monkeypatch, [gt_1030], [_strix_halo()])

    assert hardware.gpus[1].vram_bytes == 512 * 1024**2 + 63 * _GiB


def test_strix_halo_gives_way_to_a_faster_card(monkeypatch):
    rtx_4090 = _nvidia_card("NVIDIA GeForce RTX 4090", 24)
    hardware = _detect_with(monkeypatch, [rtx_4090], [_strix_halo()])

    assert hardware.gpus[1].vram_bytes == 0


def test_rtx_3060_defaults_to_the_12_gb_card():
    gpu = create_synthetic_gpu("RTX 3060")
    assert gpu.vram_bytes == 12 * _GiB
    assert gpu.memory_bandwidth_gbps == 360.0


def test_vram_picks_the_matching_memory_variant():
    gpu = create_synthetic_gpu("RTX 3060", vram_override_gb=8)
    assert gpu.memory_bandwidth_gbps == 240.0
    twelve = create_synthetic_gpu("RTX 3060", vram_override_gb=12)
    assert twelve.memory_bandwidth_gbps == 360.0
