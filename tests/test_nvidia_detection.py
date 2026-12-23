import builtins
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import whichllm.hardware.nvidia as nvidia
from whichllm.hardware.nvidia import (
    _lookup_compute_capability,
    _make_nvidia_gpu,
    detect_nvidia_gpus,
)


def test_nvidia_smi_fallback_when_pynvml_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pynvml":
            raise ImportError
        return real_import(name, *args, **kwargs)

    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout="NVIDIA GeForce RTX 5060 Ti, 16303\n")

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(subprocess, "run", fake_run)

    gpus = detect_nvidia_gpus()

    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GeForce RTX 5060 Ti"
    assert gpus[0].vendor == "nvidia"
    assert gpus[0].vram_bytes == 16303 * 1024**2


def test_nvidia_smi_fallback_applies_rtx_a3000_laptop_catalog(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pynvml":
            raise ImportError
        return real_import(name, *args, **kwargs)

    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout="NVIDIA RTX A3000 Laptop GPU, 6144 MiB\n")

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(subprocess, "run", fake_run)

    gpus = detect_nvidia_gpus()

    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA RTX A3000 Laptop GPU"
    assert gpus[0].compute_capability == (8, 6)
    assert gpus[0].memory_bandwidth_gbps == 264.0


def test_nvidia_smi_fallback_resolves_laptop_5090_via_dbgpu(monkeypatch):
    # Regression for #74: a laptop RTX 5090 must not inherit the desktop
    # 1792 GB/s bandwidth. dbgpu carries "GeForce RTX 5090 Mobile" (~896).
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pynvml":
            raise ImportError
        return real_import(name, *args, **kwargs)

    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout="NVIDIA GeForce RTX 5090 Laptop GPU, 24564 MiB\n")

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(subprocess, "run", fake_run)

    gpus = detect_nvidia_gpus()

    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GeForce RTX 5090 Laptop GPU"
    bw = gpus[0].memory_bandwidth_gbps
    assert bw is not None
    assert bw < 1500.0  # mobile ~896, not the 1792 desktop value


def test_nvidia_smi_fallback_when_nvml_init_fails(monkeypatch):
    class FakeNVMLError(Exception):
        pass

    fake_pynvml = SimpleNamespace(
        NVMLError=FakeNVMLError,
        nvmlInit=Mock(side_effect=FakeNVMLError("NVML unavailable")),
    )
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pynvml":
            return fake_pynvml
        return real_import(name, *args, **kwargs)

    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout="NVIDIA DGX Spark, 128000 MiB\n")

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(subprocess, "run", fake_run)

    gpus = detect_nvidia_gpus()

    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA DGX Spark"
    assert gpus[0].vendor == "nvidia"
    assert gpus[0].vram_bytes == 128000 * 1024**2
    assert gpus[0].shared_memory is True


def test_nvidia_smi_fallback_detects_gb10_with_na_memory(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pynvml":
            raise ImportError
        return real_import(name, *args, **kwargs)

    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout="NVIDIA GB10, [N/A]\n")

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        "whichllm.hardware.memory.detect_ram_bytes", lambda: 128 * 1024**3
    )

    gpus = detect_nvidia_gpus()

    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GB10"
    assert gpus[0].vendor == "nvidia"
    assert gpus[0].vram_bytes == 128 * 1024**3
    assert gpus[0].shared_memory is True
    assert gpus[0].compute_capability == (12, 1)
    assert gpus[0].memory_bandwidth_gbps == 273.0


def test_nvml_detects_gb10_when_memory_info_is_unavailable(monkeypatch):
    class FakeNVMLError(Exception):
        pass

    handle = object()
    fake_pynvml = SimpleNamespace(
        NVMLError=FakeNVMLError,
        nvmlInit=Mock(),
        nvmlDeviceGetCount=Mock(return_value=1),
        nvmlSystemGetDriverVersion=Mock(return_value=b"580.142"),
        nvmlSystemGetCudaDriverVersion_v2=Mock(return_value=12010),
        nvmlDeviceGetHandleByIndex=Mock(return_value=handle),
        nvmlDeviceGetName=Mock(return_value="NVIDIA GB10"),
        nvmlDeviceGetMemoryInfo=Mock(side_effect=FakeNVMLError("not supported")),
        nvmlShutdown=Mock(),
    )
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pynvml":
            return fake_pynvml
        return real_import(name, *args, **kwargs)

    def fake_run(*args, **kwargs):
        raise AssertionError("nvidia-smi fallback should not be used")

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        "whichllm.hardware.memory.detect_ram_bytes", lambda: 128 * 1024**3
    )

    gpus = detect_nvidia_gpus()

    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GB10"
    assert gpus[0].vendor == "nvidia"
    assert gpus[0].vram_bytes == 128 * 1024**3
    assert gpus[0].shared_memory is True
    assert gpus[0].compute_capability == (12, 1)
    assert gpus[0].cuda_version == "12.1"
    assert gpus[0].memory_bandwidth_gbps == 273.0


def test_nvidia_smi_fallback_returns_empty_on_command_failure(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pynvml":
            raise ImportError
        return real_import(name, *args, **kwargs)

    def fake_run(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(subprocess, "run", fake_run)

    assert detect_nvidia_gpus() == []


@pytest.mark.parametrize(
    "name", ["NVIDIA Jetson AGX Xavier", "NVIDIA Jetson Xavier NX"]
)
def test_xavier_smi_uses_system_ram_when_dedicated_memory_is_unavailable(
    monkeypatch, name
):
    monkeypatch.setattr(
        nvidia.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=f"{name}, [N/A]\n"),
    )
    monkeypatch.setattr(
        "whichllm.hardware.memory.detect_ram_bytes", lambda: 16 * 1024**3
    )

    gpus = nvidia._detect_nvidia_gpus_via_smi()

    assert len(gpus) == 1
    assert gpus[0].name == name
    assert gpus[0].shared_memory is True
    assert gpus[0].vram_bytes == 16 * 1024**3


@pytest.mark.parametrize(
    "name", [b"NVIDIA Jetson AGX Xavier", "NVIDIA Jetson Xavier NX"]
)
def test_xavier_nvml_uses_system_ram_when_memory_query_fails(monkeypatch, name):
    class FakeNVMLError(Exception):
        pass

    fake = SimpleNamespace(
        NVMLError=FakeNVMLError,
        nvmlInit=Mock(),
        nvmlDeviceGetCount=Mock(return_value=1),
        nvmlDeviceGetHandleByIndex=Mock(return_value=object()),
        nvmlDeviceGetName=Mock(return_value=name),
        nvmlDeviceGetMemoryInfo=Mock(side_effect=FakeNVMLError("not supported")),
        nvmlShutdown=Mock(),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake)
    monkeypatch.setattr(
        "whichllm.hardware.memory.detect_ram_bytes", lambda: 32 * 1024**3
    )

    gpus = detect_nvidia_gpus()

    assert len(gpus) == 1
    assert gpus[0].name == (name.decode() if isinstance(name, bytes) else name)
    assert gpus[0].shared_memory is True
    assert gpus[0].vram_bytes == 32 * 1024**3
    fake.nvmlShutdown.assert_called_once()


@pytest.mark.parametrize(
    "name",
    ["RTX 5090", "RTX 5080", "RTX 5070 Ti", "RTX 5070", "RTX 5060 Ti", "RTX 5060"],
)
def test_consumer_blackwell_is_capability_12(name):
    # nvidia-smi reports 12.0 here; 10.0 belongs to the data center parts.
    assert _lookup_compute_capability(f"NVIDIA GeForce {name}") == (12, 0)


@pytest.mark.parametrize(
    "name",
    [
        "NVIDIA RTX A1000",
        "NVIDIA Quadro P1000",
        "NVIDIA T400 4GB",
        "NVIDIA Jetson T4000",
    ],
)
def test_compute_capability_does_not_match_short_key_prefix(name):
    assert _lookup_compute_capability(name) is None


@pytest.mark.parametrize(
    ("name", "capability"),
    [
        ("Tesla V100S-PCIE-32GB", (7, 0)),
        ("Quadro GV100", (7, 0)),
        ("Quadro GP100", (6, 0)),
        ("NVIDIA T4G", (7, 5)),
        ("NVIDIA A100X", (8, 0)),
        ("NVIDIA RTX A4000H", (8, 6)),
        ("NVIDIA L40G", (8, 9)),
        ("NVIDIA GH200 480GB", (9, 0)),
    ],
)
def test_cards_named_after_another_card_keep_their_capability(name, capability):
    # A letter before or after the shorter name keeps it from matching, so
    # each of these needs an entry of its own.
    assert _lookup_compute_capability(name) == capability


def test_compute_capability_keeps_l40s_and_hyphenated_datacenter_names():
    assert _lookup_compute_capability("NVIDIA L40S") == (8, 9)
    assert _lookup_compute_capability("NVIDIA A100-SXM4-80GB") == (8, 0)
    assert _lookup_compute_capability("Tesla P100-PCIE-16GB") == (6, 0)
    assert _lookup_compute_capability("Tesla T4") == (7, 5)


def test_a_tool_that_ignores_the_query_is_not_a_gpu(monkeypatch):
    # #190: a wrapper named nvidia-smi on a Jetson printed its own table and
    # exited 0, and its first row became a 1 MB GPU with compute capability 8.9.
    table = (
        "+--------------------------------------------------------------+\n"
        "| NVIDIA-SMI emulated (tegrastats)    L4T: # R35 (release), "
        "REVISION: 1.0, GCID: 31346300 |\n"
        "+--------------------------------------------------------------+\n"
    )
    monkeypatch.setattr(
        nvidia.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=table)
    )

    assert nvidia._detect_nvidia_gpus_via_smi() == []


@pytest.mark.parametrize(
    ("name", "vram_gb", "capability", "bandwidth"),
    [
        ("Tesla V100S-PCIE-32GB", 32, (7, 0), 1130.0),
        ("NVIDIA A800-SXM4-80GB", 80, (8, 0), 2040.0),
        ("NVIDIA A800 80GB PCIe", 80, (8, 0), 1940.0),
        ("NVIDIA A800 40GB Active", 40, (8, 0), 1560.0),
        ("NVIDIA GH200 480GB", 96, (9, 0), 4000.0),
        ("NVIDIA GH200 144G HBM3e", 144, (9, 0), 4900.0),
        ("NVIDIA H800 PCIe", 80, (9, 0), 2040.0),
        ("NVIDIA T4G", 16, (7, 5), 320.0),
        ("NVIDIA A10G", 24, (8, 6), 600.2),
        ("NVIDIA A40", 48, (8, 6), 695.8),
        ("NVIDIA T400 4GB", 4, (7, 5), 80.0),
        ("Quadro P1000", 4, (6, 1), 96.13),
        ("NVIDIA RTX A1000", 8, (8, 6), 192.0),
        ("NVIDIA RTX A1000 6GB Laptop GPU", 6, (8, 6), 132.0),
        ("NVIDIA RTX A1000 Laptop GPU", 4, (8, 6), 176.0),
        ("NVIDIA RTX A2000 12GB", 12, (8, 6), 288.0),
        ("NVIDIA RTX 6000 Ada Generation", 48, (8, 9), 960.0),
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 96, (12, 0), 1790.0),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 96, (12, 0), 1790.0),
        ("NVIDIA RTX PRO 4000 Blackwell SFF Edition", 24, (12, 0), 432.0),
        ("NVIDIA GeForce GTX 780M", 4, (3, 0), 160.0),
        ("NVIDIA GeForce RTX 3050 6GB Laptop GPU", 6, (8, 6), 168.0),
        ("NVIDIA GeForce RTX 3050 Laptop GPU", 4, (8, 6), 192.0),
    ],
)
def test_the_name_the_driver_reports_resolves(name, vram_gb, capability, bandwidth):
    gpu = _make_nvidia_gpu(name, vram_gb * 1024**3, detected_by="test")

    assert gpu.compute_capability == capability
    assert gpu.memory_bandwidth_gbps == pytest.approx(bandwidth, rel=0.01)


def test_an_unknown_nvidia_card_resolves_nothing():
    gpu = _make_nvidia_gpu("NVIDIA Z9999", 8 * 1024**3, detected_by="test")

    assert gpu.compute_capability is None
    assert gpu.memory_bandwidth_gbps is None
