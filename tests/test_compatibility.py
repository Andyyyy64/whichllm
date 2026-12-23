"""Tests for compatibility checking."""

import pytest

from whichllm.constants import _GiB
from whichllm.engine.compatibility import check_compatibility
from whichllm.engine.multi_gpu import PER_DEVICE_RUNTIME_BUFFER_BYTES
from whichllm.hardware.memory import estimate_usable_ram
from whichllm.hardware.types import GPUInfo, HardwareInfo
from whichllm.models.shape import ModelShape
from whichllm.models.types import GGUFVariant, ModelInfo


def _make_model(
    params: int = 7_000_000_000, context_length: int | None = None
) -> ModelInfo:
    return ModelInfo(
        id="test/model",
        family_id="test/model",
        name="model",
        parameter_count=params,
        context_length=context_length,
    )


def _make_variant(size: int = 4_000_000_000) -> GGUFVariant:
    return GGUFVariant(
        filename="model-Q4_K_M.gguf", quant_type="Q4_K_M", file_size_bytes=size
    )


def _make_hardware(
    vram: int = 0, ram: int = 16 * 1024**3, disk: int = 100 * 1024**3, **gpu_kwargs
) -> HardwareInfo:
    gpus = []
    if vram > 0:
        gpus.append(
            GPUInfo(
                name="Test GPU",
                vendor=gpu_kwargs.get("vendor", "nvidia"),
                vram_bytes=vram,
                compute_capability=gpu_kwargs.get("cc", (8, 6)),
                memory_bandwidth_gbps=gpu_kwargs.get("bw", 500.0),
            )
        )
    return HardwareInfo(
        gpus=gpus,
        cpu_name="Test CPU",
        cpu_cores=8,
        has_avx2=True,
        ram_bytes=ram,
        disk_free_bytes=disk,
        os="linux",
    )


def test_full_gpu_fit():
    model = _make_model()
    variant = _make_variant(4_000_000_000)
    hw = _make_hardware(vram=24 * 1024**3)  # 24GB VRAM
    result = check_compatibility(model, variant, hw)
    assert result.can_run is True
    assert result.fit_type == "full_gpu"


def test_partial_offload():
    model = _make_model()
    variant = _make_variant(20_000_000_000)  # 20GB model
    hw = _make_hardware(vram=8 * 1024**3, ram=64 * 1024**3)  # 8GB VRAM, 64GB RAM
    result = check_compatibility(model, variant, hw)
    assert result.can_run is True
    assert result.fit_type == "partial_offload"
    assert 0.0 < result.offload_ratio < 1.0
    assert any("offload" in w.lower() for w in result.warnings)


def test_usable_vram_budget_can_turn_full_gpu_into_partial_offload():
    model = _make_model()
    variant = _make_variant(7_000_000_000)
    hw = _make_hardware(vram=8 * _GiB, ram=64 * _GiB)
    hw.gpus[0].usable_vram_bytes = 6 * _GiB

    result = check_compatibility(model, variant, hw)

    assert result.can_run is True
    assert result.fit_type == "partial_offload"
    assert result.vram_available_bytes == 6 * _GiB


def test_ram_budget_limits_partial_offload_pool():
    model = _make_model()
    variant = _make_variant(20_000_000_000)
    hw = _make_hardware(vram=8 * _GiB, ram=64 * _GiB)
    hw.ram_budget_bytes = 4 * _GiB

    result = check_compatibility(model, variant, hw)

    assert result.can_run is False
    assert "Insufficient memory" in result.warnings[-1]


def test_ram_budget_caps_shared_memory_gpu_fit_pool():
    model = _make_model()
    variant = _make_variant(12_000_000_000)
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="Apple M2",
                vendor="apple",
                vram_bytes=16 * _GiB,
                usable_vram_bytes=15 * _GiB,
                memory_bandwidth_gbps=100.0,
                shared_memory=True,
            )
        ],
        cpu_name="Apple M2",
        cpu_cores=8,
        ram_bytes=16 * _GiB,
        ram_budget_bytes=8 * _GiB,
        disk_free_bytes=100 * _GiB,
        os="darwin",
    )

    result = check_compatibility(model, variant, hw)

    assert result.can_run is False
    assert result.vram_available_bytes == 8 * _GiB


def test_shared_memory_manual_vram_override_caps_available_gpu_memory():
    model = _make_model(8_000_000_000)
    variant = _make_variant(4_000_000_000)
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="Intel UHD Graphics",
                vendor="intel",
                vram_bytes=1 * _GiB,
                shared_memory=True,
                vram_overridden=True,
            )
        ],
        cpu_name="Intel CPU",
        cpu_cores=8,
        ram_bytes=32 * _GiB,
        disk_free_bytes=100 * _GiB,
        os="linux",
    )

    result = check_compatibility(model, variant, hw)

    assert result.can_run is True
    assert result.vram_available_bytes == 1 * _GiB
    assert result.fit_type == "cpu_only"


def test_shared_memory_amd_apu_uses_system_memory_pool():
    model = _make_model(120_000_000_000)
    variant = _make_variant(55_000_000_000)
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="STRXLGEN",
                vendor="amd",
                vram_bytes=512 * 1024**2,
                memory_bandwidth_gbps=256.0,
                shared_memory=True,
            )
        ],
        cpu_name="AMD Ryzen AI MAX+ 395",
        cpu_cores=16,
        ram_bytes=128 * 1024**3,
        disk_free_bytes=200 * 1024**3,
        os="linux",
    )

    result = check_compatibility(model, variant, hw)

    assert result.can_run is True
    assert result.fit_type == "full_gpu"
    assert result.vram_available_bytes == estimate_usable_ram(hw.ram_bytes)
    assert not any("offload" in w.lower() for w in result.warnings)
    assert not any("cpu only" in w.lower() for w in result.warnings)


def _radeon_780m_laptop(gtt_bytes: int = 15 * _GiB) -> HardwareInfo:
    """A 32 GB laptop with a 512 MB carve-out."""
    return HardwareInfo(
        gpus=[
            GPUInfo(
                name="Radeon 780M",
                vendor="amd",
                vram_bytes=512 * 1024**2 + 15 * _GiB,
                memory_bandwidth_gbps=60.0,
                shared_memory=True,
                gtt_bytes=gtt_bytes,
            )
        ],
        cpu_name="AMD Ryzen 7 7840U",
        cpu_cores=8,
        ram_bytes=31 * _GiB,
        disk_free_bytes=200 * _GiB,
        os="linux",
    )


def test_amd_apu_keeps_the_layers_past_its_gtt_on_the_cpu():
    model = _make_model(30_000_000_000)
    variant = _make_variant(18 * _GiB)

    result = check_compatibility(model, variant, _radeon_780m_laptop())

    assert result.can_run is True
    assert result.fit_type == "partial_offload"
    assert any("shared system memory" in w for w in result.warnings)


def test_amd_apu_does_not_count_its_gtt_twice():
    # 15.5 GB on the GPU and 26.35 GB of usable RAM, but the two share the
    # 15 GB GTT, so a 27 GB model does not fit.
    model = _make_model(45_000_000_000)
    variant = _make_variant(27 * _GiB)

    result = check_compatibility(model, variant, _radeon_780m_laptop())

    assert result.can_run is False


def test_amd_apu_with_an_unknown_gtt_does_not_offload():
    model = _make_model(30_000_000_000)
    variant = _make_variant(18 * _GiB)

    result = check_compatibility(model, variant, _radeon_780m_laptop(gtt_bytes=0))

    assert result.fit_type == "cpu_only"


def test_windows_shared_memory_amd_apu_does_not_emit_rocm_warning():
    model = _make_model(8_000_000_000)
    variant = _make_variant(6_000_000_000)
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="AMD Ryzen AI 9 HX 370 w/ Radeon 890M",
                vendor="amd",
                vram_bytes=0,
                memory_bandwidth_gbps=120.0,
                shared_memory=True,
            )
        ],
        cpu_name="AMD Ryzen AI 9 HX 370",
        cpu_cores=12,
        ram_bytes=16 * 1024**3,
        disk_free_bytes=100 * 1024**3,
        os="windows",
    )

    result = check_compatibility(model, variant, hw)

    assert result.can_run is True
    assert result.fit_type == "full_gpu"
    assert result.vram_available_bytes == estimate_usable_ram(hw.ram_bytes)
    assert not any("rocm" in w.lower() for w in result.warnings)
    assert not any("offload" in w.lower() for w in result.warnings)


def test_shared_memory_igpu_is_not_summed_with_dedicated_gpu():
    model = _make_model(20_000_000_000)
    variant = _make_variant(14 * 1024**3)
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 4060",
                vendor="nvidia",
                vram_bytes=8 * 1024**3,
                memory_bandwidth_gbps=272.0,
            ),
            GPUInfo(
                name="Intel(R) Arc(TM) Graphics",
                vendor="intel",
                vram_bytes=0,
                shared_memory=True,
            ),
        ],
        cpu_name="Intel CPU",
        cpu_cores=12,
        ram_bytes=32 * 1024**3,
        disk_free_bytes=100 * 1024**3,
        os="windows",
    )

    result = check_compatibility(model, variant, hw)

    assert result.can_run is True
    assert result.fit_type == "partial_offload"
    assert result.vram_available_bytes == 8 * 1024**3
    assert any("offloaded to CPU RAM" in w for w in result.warnings)


def test_shared_memory_2gb_igpu_with_auto_headroom_does_not_hijack_dedicated_gpu():
    from whichllm.commands.ranking import apply_default_budgets

    model = _make_model(32_000_000_000)
    variant = _make_variant(19 * _GiB)
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 4060 Laptop GPU",
                vendor="nvidia",
                vram_bytes=8 * _GiB,
                memory_bandwidth_gbps=256.0,
            ),
            GPUInfo(
                name="AMD Radeon 780M",
                vendor="amd",
                vram_bytes=2 * _GiB,
                memory_bandwidth_gbps=90.0,
                shared_memory=True,
            ),
        ],
        cpu_name="AMD Ryzen 7",
        cpu_cores=8,
        ram_bytes=32 * _GiB,
        disk_free_bytes=100 * _GiB,
        os="windows",
    )
    apply_default_budgets(hw)

    result = check_compatibility(model, variant, hw)

    assert result.can_run is True
    assert result.fit_type == "partial_offload"
    assert result.vram_available_bytes == hw.gpus[0].usable_vram_bytes
    assert result.vram_available_bytes < 8 * _GiB


def test_shared_memory_igpu_headroom_does_not_promote_to_usable_ram():
    from whichllm.commands.ranking import apply_default_budgets

    model = _make_model(7_000_000_000)
    variant = _make_variant(4 * _GiB)
    hw_2gb = HardwareInfo(
        gpus=[
            GPUInfo(
                name="AMD Radeon 780M",
                vendor="amd",
                vram_bytes=2 * _GiB,
                memory_bandwidth_gbps=90.0,
                shared_memory=True,
            )
        ],
        cpu_name="AMD Ryzen 7",
        cpu_cores=8,
        ram_bytes=32 * _GiB,
        disk_free_bytes=100 * _GiB,
        os="linux",
    )
    apply_default_budgets(hw_2gb)

    res_2gb = check_compatibility(model, variant, hw_2gb)
    assert res_2gb.vram_available_bytes == int(1.5 * _GiB)
    assert res_2gb.fit_type != "full_gpu"

    hw_4gb = HardwareInfo(
        gpus=[
            GPUInfo(
                name="AMD Radeon 780M",
                vendor="amd",
                vram_bytes=4 * _GiB,
                usable_vram_bytes=int(1.5 * _GiB),
                memory_bandwidth_gbps=90.0,
                shared_memory=True,
            )
        ],
        cpu_name="AMD Ryzen 7",
        cpu_cores=8,
        ram_bytes=32 * _GiB,
        disk_free_bytes=100 * _GiB,
        os="linux",
    )

    res_4gb = check_compatibility(model, variant, hw_4gb)
    assert res_4gb.vram_available_bytes == int(1.5 * _GiB)
    assert res_4gb.fit_type != "full_gpu"


def test_homogeneous_multi_gpu_uses_conservative_fit_budget():
    model = _make_model(1_000_000_000)
    variant = _make_variant(int(46 * _GiB))
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 4090",
                vendor="nvidia",
                vram_bytes=24 * _GiB,
                compute_capability=(8, 9),
                memory_bandwidth_gbps=1008.0,
            ),
            GPUInfo(
                name="NVIDIA GeForce RTX 4090",
                vendor="nvidia",
                vram_bytes=24 * _GiB,
                compute_capability=(8, 9),
                memory_bandwidth_gbps=1008.0,
            ),
        ],
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_bytes=128 * _GiB,
        disk_free_bytes=200 * _GiB,
        os="linux",
    )

    result = check_compatibility(model, variant, hw)

    assert result.can_run is True
    assert result.fit_type == "partial_offload"
    assert result.uses_multi_gpu is True
    assert result.vram_available_bytes == 48 * _GiB
    assert result.multi_gpu_effective_vram_bytes is not None
    assert result.multi_gpu_effective_vram_bytes < result.vram_available_bytes
    assert any("conservative layer-split budget" in w for w in result.warnings)


def _rtx4090_plus_3060() -> HardwareInfo:
    return HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 4090",
                vendor="nvidia",
                vram_bytes=24 * _GiB,
                compute_capability=(8, 9),
                memory_bandwidth_gbps=1008.0,
            ),
            GPUInfo(
                name="NVIDIA GeForce RTX 3060",
                vendor="nvidia",
                vram_bytes=12 * _GiB,
                compute_capability=(8, 6),
                memory_bandwidth_gbps=360.0,
            ),
        ],
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_bytes=64 * _GiB,
        disk_free_bytes=200 * _GiB,
        os="linux",
    )


def test_model_that_fits_one_card_is_not_split():
    result = check_compatibility(
        _make_model(), _make_variant(20 * _GiB), _rtx4090_plus_3060()
    )

    assert result.fit_type == "full_gpu"
    assert result.uses_multi_gpu is False
    assert result.multi_gpu_speed_factor == 1.0
    assert not any("Multi-GPU" in w or "multi-GPU" in w for w in result.warnings)


def test_split_speed_follows_each_cards_bandwidth():
    result = check_compatibility(
        _make_model(), _make_variant(28 * _GiB), _rtx4090_plus_3060()
    )

    # 2/3 of the layers at 1008 GB/s, 1/3 at 360 GB/s: about 0.63x of reading
    # everything on the 4090, times the 5% sync allowance.
    assert result.uses_multi_gpu is True
    assert 0.55 < result.multi_gpu_speed_factor < 0.65


def _two_cards(first: tuple[str, int, float], second: tuple[str, int, float]):
    return HardwareInfo(
        gpus=[
            GPUInfo(
                name=name,
                vendor="nvidia",
                vram_bytes=vram_gb * _GiB,
                compute_capability=(8, 6),
                memory_bandwidth_gbps=bandwidth,
            )
            for name, vram_gb, bandwidth in (first, second)
        ],
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_bytes=64 * _GiB,
        disk_free_bytes=200 * _GiB,
        os="linux",
    )


def test_split_speed_is_relative_to_the_largest_card_not_the_fastest():
    """The ranking estimates the speed on the card with the most memory and
    multiplies by this factor. Next to a faster, smaller card the split reads
    faster than the large card alone, so the factor is above 1."""
    hw = _two_cards(
        ("NVIDIA GeForce RTX 4060 Ti", 16, 288.0),
        ("NVIDIA GeForce RTX 3080", 10, 760.0),
    )

    result = check_compatibility(_make_model(), _make_variant(20 * _GiB), hw)

    assert result.uses_multi_gpu is True
    # 16/26 of the layers at 288 GB/s and 10/26 at 760 GB/s read like one
    # card at 378 GB/s: 1.31x the RTX 4060 Ti, times the 5% sync allowance.
    assert result.multi_gpu_speed_factor == pytest.approx(1.248, abs=0.005)


def test_split_speed_does_not_depend_on_the_order_of_the_cards():
    rtx_3090 = ("NVIDIA GeForce RTX 3090", 24, 936.0)
    rtx_4090 = ("NVIDIA GeForce RTX 4090", 24, 1008.0)
    model, variant = _make_model(), _make_variant(40 * _GiB)

    slow_first = check_compatibility(model, variant, _two_cards(rtx_3090, rtx_4090))
    fast_first = check_compatibility(model, variant, _two_cards(rtx_4090, rtx_3090))

    # With equal memory the first card listed is the one the speed is
    # estimated on; the split's own read rate is the same either way.
    assert slow_first.uses_multi_gpu and fast_first.uses_multi_gpu
    assert slow_first.multi_gpu_speed_factor * 936.0 == pytest.approx(
        fast_first.multi_gpu_speed_factor * 1008.0
    )


def test_heterogeneous_multi_gpu_warns_about_split_assumptions():
    model = _make_model()
    variant = _make_variant(28 * _GiB)
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 4090",
                vendor="nvidia",
                vram_bytes=24 * _GiB,
                compute_capability=(8, 9),
                memory_bandwidth_gbps=1008.0,
            ),
            GPUInfo(
                name="NVIDIA GeForce RTX 3060",
                vendor="nvidia",
                vram_bytes=12 * _GiB,
                compute_capability=(8, 6),
                memory_bandwidth_gbps=360.0,
            ),
        ],
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_bytes=64 * _GiB,
        disk_free_bytes=200 * _GiB,
        os="linux",
    )

    result = check_compatibility(model, variant, hw)

    assert result.can_run is True
    assert result.uses_multi_gpu is True
    assert result.multi_gpu_effective_vram_bytes is not None
    assert result.multi_gpu_effective_vram_bytes < 36 * _GiB
    assert any("Heterogeneous multi-GPU" in w for w in result.warnings)


def test_multiple_shared_memory_gpus_are_not_summed():
    model = _make_model(120_000_000_000)
    variant = _make_variant(70 * _GiB)
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="Integrated GPU A",
                vendor="amd",
                vram_bytes=0,
                memory_bandwidth_gbps=120.0,
                shared_memory=True,
            ),
            GPUInfo(
                name="Integrated GPU B",
                vendor="intel",
                vram_bytes=0,
                shared_memory=True,
            ),
        ],
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_bytes=64 * _GiB,
        disk_free_bytes=200 * _GiB,
        os="linux",
    )

    result = check_compatibility(model, variant, hw)

    assert result.vram_available_bytes == estimate_usable_ram(hw.ram_bytes)
    assert result.multi_gpu_effective_vram_bytes is None
    assert result.fit_type == "cpu_only"
    assert any("shared-memory GPUs are not pooled" in w for w in result.warnings)


def test_apple_silicon_does_not_double_count_unified_memory():
    """Apple Silicon uses unified memory: vram_bytes IS the system RAM.
    The fit checker must not add a separate offload pool on top."""
    model = _make_model(70_000_000_000)
    variant = _make_variant(40_000_000_000)  # 40 GB model
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="Apple M2 Max",
                vendor="apple",
                vram_bytes=32 * 1024**3,  # 32 GB unified memory
                memory_bandwidth_gbps=400.0,
                shared_memory=True,
            )
        ],
        cpu_name="Apple M2 Max",
        cpu_cores=12,
        ram_bytes=32 * 1024**3,
        disk_free_bytes=200 * 1024**3,
        os="darwin",
    )

    result = check_compatibility(model, variant, hw)

    # Model (40 GB) exceeds unified memory (32 GB). There is no separate
    # CPU RAM pool to spill into, so this must NOT be partial_offload.
    assert result.fit_type != "partial_offload", (
        "Apple Silicon should not get partial_offload — unified memory "
        "cannot be double-counted as GPU VRAM + CPU RAM offload pool"
    )
    assert not any("offloaded to CPU RAM" in w for w in result.warnings)


def test_apple_silicon_full_gpu_fit():
    """A model that fits within unified memory should be full_gpu."""
    model = _make_model(7_000_000_000)
    variant = _make_variant(4_000_000_000)  # 4 GB model
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="Apple M4 Pro",
                vendor="apple",
                vram_bytes=24 * 1024**3,
                memory_bandwidth_gbps=273.0,
                shared_memory=True,
            )
        ],
        cpu_name="Apple M4 Pro",
        cpu_cores=14,
        ram_bytes=24 * 1024**3,
        disk_free_bytes=200 * 1024**3,
        os="darwin",
    )

    result = check_compatibility(model, variant, hw)

    assert result.can_run is True
    assert result.fit_type == "full_gpu"
    assert not any("offload" in w.lower() for w in result.warnings)


def test_apple_silicon_vendor_guard_handles_legacy_shared_memory_false():
    """Even if a cached/older GPUInfo has shared_memory=False, the
    vendor=='apple' guard should still prevent double-counting."""
    model = _make_model(70_000_000_000)
    variant = _make_variant(40_000_000_000)  # 40 GB model
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="Apple M2 Max",
                vendor="apple",
                vram_bytes=32 * 1024**3,
                memory_bandwidth_gbps=400.0,
                shared_memory=False,  # legacy/cached object
            )
        ],
        cpu_name="Apple M2 Max",
        cpu_cores=12,
        ram_bytes=32 * 1024**3,
        disk_free_bytes=200 * 1024**3,
        os="darwin",
    )

    result = check_compatibility(model, variant, hw)

    assert result.fit_type != "partial_offload", (
        "vendor='apple' guard must prevent double-counting even when "
        "shared_memory=False (cached/older GPUInfo)"
    )
    assert not any("offloaded to CPU RAM" in w for w in result.warnings)


def test_cpu_only():
    model = _make_model(1_000_000_000)
    variant = _make_variant(600_000_000)
    hw = _make_hardware(vram=0, ram=16 * 1024**3)  # No GPU
    result = check_compatibility(model, variant, hw)
    assert result.can_run is True
    assert result.fit_type == "cpu_only"


def test_insufficient_memory():
    model = _make_model(70_000_000_000)
    variant = _make_variant(40_000_000_000)
    hw = _make_hardware(vram=0, ram=8 * 1024**3)  # Only 8GB RAM, no GPU
    result = check_compatibility(model, variant, hw)
    assert result.can_run is False


def test_low_compute_capability():
    model = _make_model()
    variant = _make_variant(4_000_000_000)
    hw = _make_hardware(vram=24 * 1024**3, cc=(4, 0))  # Very old GPU
    result = check_compatibility(model, variant, hw)
    assert result.can_run is True  # Still runs, just with warning
    assert any("compute capability" in w.lower() for w in result.warnings)


def test_insufficient_disk():
    model = _make_model()
    variant = _make_variant(50_000_000_000)  # 50GB file
    hw = _make_hardware(vram=80 * 1024**3, disk=10 * 1024**3)  # Only 10GB disk
    result = check_compatibility(model, variant, hw)
    assert result.can_run is False
    assert any("disk" in w.lower() for w in result.warnings)


def test_context_fits_true_when_model_supports():
    model = _make_model(context_length=131072)
    variant = _make_variant()
    hw = _make_hardware(vram=24 * 1024**3)
    result = check_compatibility(model, variant, hw, context_length=32768)
    assert result.context_fits is True


def test_context_fits_false_when_model_too_small():
    model = _make_model(context_length=8192)
    variant = _make_variant()
    hw = _make_hardware(vram=24 * 1024**3)
    result = check_compatibility(model, variant, hw, context_length=32768)
    assert result.context_fits is False
    assert any("max context" in w.lower() for w in result.warnings)


def test_context_fits_unknown_is_true():
    model = _make_model(context_length=None)
    variant = _make_variant()
    hw = _make_hardware(vram=24 * 1024**3)
    result = check_compatibility(model, variant, hw, context_length=32768)
    assert result.context_fits is True


# --------------- per-device multi-GPU planning ---------------


def _dual_gpu_hardware(small: int, large: int, *, ram: int = 64 * _GiB) -> HardwareInfo:
    return HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce GTX 1660 SUPER",
                vendor="nvidia",
                vram_bytes=small,
                compute_capability=(7, 5),
                memory_bandwidth_gbps=336.0,
            ),
            GPUInfo(
                name="NVIDIA GeForce RTX 5060 Ti",
                vendor="nvidia",
                vram_bytes=large,
                compute_capability=(10, 0),
                memory_bandwidth_gbps=448.0,
            ),
        ],
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_bytes=ram,
        disk_free_bytes=200 * _GiB,
        os="linux",
    )


def test_unequal_gpus_report_a_share_per_device():
    result = check_compatibility(
        _make_model(), _make_variant(17 * _GiB), _dual_gpu_hardware(6 * _GiB, 16 * _GiB)
    )

    assert result.fit_type == "full_gpu"
    assert result.uses_multi_gpu is True
    devices = result.placement.devices
    assert len(devices) == 2
    small, large = devices
    assert small.name == "NVIDIA GeForce GTX 1660 SUPER"
    assert small.budget_bytes == 6 * _GiB - PER_DEVICE_RUNTIME_BUFFER_BYTES
    assert large.budget_bytes == 16 * _GiB - PER_DEVICE_RUNTIME_BUFFER_BYTES
    assert 0 < small.weight_bytes < large.weight_bytes
    assert small.fits is True
    assert large.fits is True
    # The whole estimate lands somewhere in the plan.
    assert abs(
        sum(device.required_bytes for device in devices) - result.vram_required_bytes
    ) <= (2 * len(devices))


def test_multi_gpu_budget_keeps_a_runtime_buffer_per_device():
    result = check_compatibility(
        _make_model(), _make_variant(17 * _GiB), _dual_gpu_hardware(6 * _GiB, 16 * _GiB)
    )

    assert result.uses_multi_gpu is True
    assert result.multi_gpu_effective_vram_bytes is not None
    budgets = 22 * _GiB - 2 * PER_DEVICE_RUNTIME_BUFFER_BYTES
    assert result.multi_gpu_effective_vram_bytes == int(budgets * 0.90)
    assert result.multi_gpu_effective_vram_bytes < result.vram_available_bytes


def test_device_below_its_runtime_buffer_keeps_the_other_card_usable():
    """A card that cannot pay its buffer must not zero the remaining GPU."""
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 5060 Ti",
                vendor="nvidia",
                vram_bytes=256 * 1024**2,
                compute_capability=(10, 0),
                memory_bandwidth_gbps=448.0,
            ),
            GPUInfo(
                name="NVIDIA GeForce GTX 1660 SUPER",
                vendor="nvidia",
                vram_bytes=6 * _GiB,
                compute_capability=(7, 5),
                memory_bandwidth_gbps=336.0,
            ),
        ],
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_bytes=8 * _GiB,
        disk_free_bytes=200 * _GiB,
        os="linux",
    )

    result = check_compatibility(_make_model(), _make_variant(8 * _GiB), hw)

    # The 256 MiB card cannot host its own runtime buffer, and the remaining
    # card still gives a partial offload instead of collapsing to a CPU-only run.
    assert result.can_run is True
    assert result.fit_type == "partial_offload"
    assert result.uses_multi_gpu is False
    assert result.multi_gpu_effective_vram_bytes is None
    assert result.placement.devices == ()
    assert any("stay out of the multi-GPU pool" in w for w in result.warnings)


def test_oversized_model_keeps_its_pooled_partial_offload():
    """6 + 16 GiB with 16 GiB RAM: the split fails, the pooled offload stands."""
    result = check_compatibility(
        _make_model(),
        _make_variant(27 * _GiB),
        _dual_gpu_hardware(6 * _GiB, 16 * _GiB, ram=16 * _GiB),
    )

    assert result.can_run is True
    assert result.fit_type == "partial_offload"
    assert result.uses_multi_gpu is True
    # The pooled budget is retained instead of collapsing to one card.
    budgets = 22 * _GiB - 2 * PER_DEVICE_RUNTIME_BUFFER_BYTES
    assert result.multi_gpu_effective_vram_bytes == int(budgets * 0.90)
    assert 0.0 < result.offload_ratio < 1.0
    # The GPU-resident part of the offload is still split per device, and the
    # shares add up to the weight bytes the placement keeps on the GPUs.
    devices = result.placement.devices
    assert len(devices) == 2
    assert all(device.fits for device in devices)
    assert abs(
        sum(device.weight_bytes for device in devices)
        - result.placement.gpu_weight_bytes
    ) <= len(devices)


def test_combined_fit_is_rejected_when_one_device_cannot_hold_the_runtime_part():
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce GT 1030",
                vendor="nvidia",
                vram_bytes=900 * 1024**2,
                compute_capability=(6, 1),
                memory_bandwidth_gbps=112.0,
            ),
            GPUInfo(
                name="NVIDIA GeForce GT 1030",
                vendor="nvidia",
                vram_bytes=900 * 1024**2,
                compute_capability=(6, 1),
                memory_bandwidth_gbps=112.0,
            ),
        ],
        cpu_name="Test CPU",
        cpu_cores=8,
        ram_bytes=32 * _GiB,
        disk_free_bytes=100 * _GiB,
        os="linux",
    )

    result = check_compatibility(
        _make_model(100_000_000), _make_variant(400 * 1024**2), hw
    )

    # The pooled 1.71 GiB budget would cover the estimate, but the activation
    # buffers and framework overhead have to live on one device and fit neither.
    assert result.uses_multi_gpu is False
    assert result.fit_type == "partial_offload"
    assert result.multi_gpu_effective_vram_bytes is None
    assert any("placement rejected" in w for w in result.warnings)
    assert any("after its runtime buffer" in w for w in result.warnings)
    # The warning says what happens next: one card carries the GPU part.
    assert any("largest card alone" in w for w in result.warnings)
    assert not any("fits no device" in w for w in result.warnings)


def test_excluded_card_does_not_make_a_homogeneous_set_heterogeneous():
    """Two identical cards keep the 0.95 budget; the card left out weighs nothing."""
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 3090",
                vendor="nvidia",
                vram_bytes=24 * _GiB,
                compute_capability=(8, 6),
                memory_bandwidth_gbps=936.0,
            ),
            GPUInfo(
                name="NVIDIA GeForce RTX 3090",
                vendor="nvidia",
                vram_bytes=24 * _GiB,
                compute_capability=(8, 6),
                memory_bandwidth_gbps=936.0,
            ),
            GPUInfo(
                name="NVIDIA GeForce GT 710",
                vendor="nvidia",
                vram_bytes=256 * 1024**2,
                compute_capability=(3, 5),
                memory_bandwidth_gbps=14.4,
            ),
        ],
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_bytes=128 * _GiB,
        disk_free_bytes=500 * _GiB,
        os="linux",
    )

    # 42.78 GiB fits the 0.95 budget of the two 3090s and not the 0.90 one the
    # excluded card used to force.
    result = check_compatibility(_make_model(), _make_variant(42 * _GiB), hw)

    assert result.fit_type == "full_gpu"
    assert result.uses_multi_gpu is True
    budgets = 48 * _GiB - 2 * PER_DEVICE_RUNTIME_BUFFER_BYTES
    assert result.multi_gpu_effective_vram_bytes == int(budgets * 0.95)
    assert [device.name for device in result.placement.devices] == [
        "NVIDIA GeForce RTX 3090",
        "NVIDIA GeForce RTX 3090",
    ]
    # The card that holds nothing does not slow the split either.
    assert result.multi_gpu_speed_factor == 0.95
    assert any(
        "GT 710" in w and "stay out of the multi-GPU pool" in w for w in result.warnings
    )
    # The raw figure counts the pool, not the card that stayed out of it.
    assert any("from 48.0 GB raw VRAM" in w for w in result.warnings)


def test_moe_expert_offload_splits_across_two_gpus():
    model = ModelInfo(
        id="openai/gpt-oss-120b",
        family_id="gpt-oss-120b",
        name="gpt-oss-120b",
        parameter_count=116_829_156_672,
        parameter_count_active=5_100_000_000,
        is_moe=True,
        gguf_variants=[
            GGUFVariant(
                filename="gpt-oss-120b-MXFP4.gguf",
                quant_type="MXFP4",
                file_size_bytes=63_387_346_464,
            )
        ],
        shape=ModelShape(
            model_type="gpt_oss",
            num_layers=36,
            full_kv_bytes_per_token=18 * 2048,
            sliding_kv_bytes_per_token=18 * 2048,
            sliding_window=128,
            honors_sliding_window=True,
            hidden_size=2880,
            intermediate_size=2880,
            num_experts=128,
            experts_per_token=4,
        ),
    )
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 4090",
                vendor="nvidia",
                vram_bytes=16 * _GiB,
                compute_capability=(8, 9),
                memory_bandwidth_gbps=1008.0,
            ),
            GPUInfo(
                name="NVIDIA GeForce RTX 4090",
                vendor="nvidia",
                vram_bytes=16 * _GiB,
                compute_capability=(8, 9),
                memory_bandwidth_gbps=1008.0,
            ),
        ],
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_bytes=64 * _GiB,
        disk_free_bytes=500 * _GiB,
        os="linux",
    )

    result = check_compatibility(model, model.gguf_variants[0], hw)

    assert result.fit_type == "partial_offload"
    assert result.uses_multi_gpu is True
    assert result.placement.kind == "expert_offload"
    devices = result.placement.devices
    assert len(devices) == 2
    assert all(device.fits for device in devices)
    # The split covers the weights the experts leave on the GPUs.
    assert abs(
        sum(device.weight_bytes for device in devices)
        - result.placement.gpu_weight_bytes
    ) <= len(devices)
    assert sum(device.nonsplittable_bytes for device in devices) > 0


def test_small_card_beside_a_large_one_keeps_full_gpu():
    hw = HardwareInfo(
        gpus=[
            GPUInfo(
                name="NVIDIA GeForce RTX 5060 Ti",
                vendor="nvidia",
                vram_bytes=256 * 1024**2,
                compute_capability=(10, 0),
                memory_bandwidth_gbps=448.0,
            ),
            GPUInfo(
                name="NVIDIA GeForce RTX 5070 Ti",
                vendor="nvidia",
                vram_bytes=16 * _GiB,
                compute_capability=(12, 0),
                memory_bandwidth_gbps=896.0,
            ),
        ],
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_bytes=64 * _GiB,
        disk_free_bytes=200 * _GiB,
        os="linux",
    )

    result = check_compatibility(_make_model(), _make_variant(int(9.0 * _GiB)), hw)

    assert result.can_run is True
    assert result.fit_type == "full_gpu"
    assert result.uses_multi_gpu is False
    assert result.placement.devices == ()


def test_single_gpu_reports_no_device_split():
    result = check_compatibility(
        _make_model(), _make_variant(4 * _GiB), _make_hardware(vram=24 * _GiB)
    )

    assert result.placement.devices == ()

    assert not any("max context" in w.lower() for w in result.warnings)
