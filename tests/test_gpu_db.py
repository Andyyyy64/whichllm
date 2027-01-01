"""Tests for dbgpu-backed bandwidth resolution on detected hardware.

The detection path must never give a laptop/mobile card its desktop bandwidth
(issues #74, #61, #93). These tests pin the strict matching rules: curated
values win, the curated lookup is mobile-aware, dbgpu fills gaps, and an
unknown card resolves to None rather than a wrong guess.
"""

import pytest

from whichllm.constants import GPU_BANDWIDTH
from whichllm.hardware.gpu_db import (
    _dbgpu_index,
    _normalize_detected_name,
    _static_bandwidth,
    resolve_detected_bandwidth,
)

_GiB = 1024**3


# --- normalization ---------------------------------------------------------


def test_normalize_strips_vendor_trademark_and_maps_laptop_to_mobile():
    assert (
        _normalize_detected_name("NVIDIA GeForce RTX 5090 Laptop GPU")
        == "GeForce RTX 5090 Mobile"
    )
    assert _normalize_detected_name("Intel(R) Arc(TM) A770 Graphics") == "Arc A770"
    assert _normalize_detected_name("AMD Radeon RX 6750 XT") == "Radeon RX 6750 XT"


def test_normalize_empty_or_vendor_only():
    assert _normalize_detected_name("") == ""
    assert _normalize_detected_name("AMD") == ""


def test_normalize_adds_space_to_vram_bin_suffix():
    # #98: drivers write "12GB", dbgpu writes "12 GB".
    assert _normalize_detected_name("NVIDIA RTX A2000 12GB") == "RTX A2000 12 GB"


# --- curated lookup is mobile-aware ---------------------------------------


def test_static_bandwidth_desktop_key_does_not_claim_laptop_card():
    # "RTX 5090" desktop key (1792) must not match a Laptop driver name.
    assert _static_bandwidth("NVIDIA GeForce RTX 5090 Laptop GPU") is None
    # The desktop card itself still resolves from the curated table.
    assert _static_bandwidth("NVIDIA GeForce RTX 5090") == 1792.0


def test_static_bandwidth_keeps_curated_laptop_entry():
    # A curated key that is itself a laptop entry stays authoritative.
    assert _static_bandwidth("NVIDIA RTX A3000 Laptop GPU") == 264.0


# --- end-to-end resolution -------------------------------------------------


def test_resolve_desktop_uses_curated_value():
    assert resolve_detected_bandwidth("NVIDIA GeForce RTX 5090") == 1792.0


def test_resolve_laptop_5090_is_mobile_not_desktop():
    # The bug in #74: a laptop 5090 must not inherit the 1792 desktop value.
    bw = resolve_detected_bandwidth("NVIDIA GeForce RTX 5090 Laptop GPU", 24 * _GiB)
    assert bw is not None
    assert bw < 1500.0  # mobile 5090 is ~896 GB/s, nowhere near desktop 1792


def test_resolve_a3000_laptop_preserves_curated_264():
    assert resolve_detected_bandwidth("NVIDIA RTX A3000 Laptop GPU", 6 * _GiB) == 264.0


def test_resolve_rx_6750_xt():
    # #61: originally None. The curated table now carries it (#68); dbgpu
    # would agree (432 GB/s) if the curated entry ever went away.
    bw = resolve_detected_bandwidth("AMD Radeon RX 6750 XT", 12 * _GiB)
    assert bw == 432.0


def test_resolve_variant_qualifier_is_preserved():
    # "RTX 4060 Ti" must not collapse to the non-Ti "RTX 4060".
    bw = resolve_detected_bandwidth("NVIDIA GeForce RTX 4060 Ti", 16 * _GiB)
    assert bw is not None
    # 4060 (non-Ti) is 272 GB/s; the Ti is 288. Either way it must be a real,
    # positive value and not desktop-flagship sized.
    assert 200 < bw < 400


def test_resolve_arc_pro_b70_uses_curated_value():
    assert resolve_detected_bandwidth("Intel(R) Arc(TM) Pro B70 Graphics") == 608.0
    assert resolve_detected_bandwidth("Battlemage G31 [Intel Graphics]") == 608.0


def test_resolve_empty_name_returns_none():
    assert resolve_detected_bandwidth("") is None
    assert resolve_detected_bandwidth("Some Totally Made Up GPU 9xZ") is None


def test_resolve_known_amd_desktop_from_curated_table():
    assert resolve_detected_bandwidth("AMD Radeon RX 9070 XT") == 640.0


def test_resolve_a2000_12gb_vram_bin_from_dbgpu():
    # #98: "NVIDIA RTX A2000 12GB" reported BW: N/A. dbgpu names the bin
    # "RTX A2000 12 GB" (288 GB/s); the normalizer must bridge the spacing.
    assert resolve_detected_bandwidth("NVIDIA RTX A2000 12GB", 12 * _GiB) == 288.0


def test_resolve_ada_workstation_laptop_family_from_dbgpu():
    # The whole RTX Ada Generation Laptop workstation line reported BW: N/A:
    # dbgpu names them "RTX 2000 Mobile Ada Generation" (marker mid-string)
    # while drivers emit "RTX 2000 Ada Generation Laptop GPU" (marker last).
    # The normalizer must reconcile the two orderings so dbgpu's value is used.
    expected = {
        "NVIDIA RTX 500 Ada Generation Laptop GPU": 128.0,
        "NVIDIA RTX 1000 Ada Generation Laptop GPU": 192.0,
        "NVIDIA RTX 2000 Ada Generation Laptop GPU": 256.0,
        "NVIDIA RTX 3000 Ada Generation Laptop GPU": 256.0,
        "NVIDIA RTX 3500 Ada Generation Laptop GPU": 432.0,
        "NVIDIA RTX 4000 Ada Generation Laptop GPU": 432.0,
        "NVIDIA RTX 5000 Ada Generation Laptop GPU": 576.0,
    }
    for name, bw in expected.items():
        assert resolve_detected_bandwidth(name) == bw, name


def test_normalize_relocates_mid_string_mobile_marker():
    # Consumer laptops already carry a trailing marker and must be unchanged.
    assert (
        _normalize_detected_name("NVIDIA GeForce RTX 4060 Laptop GPU")
        == "GeForce RTX 4060 Mobile"
    )
    # dbgpu's mid-string marker is moved to the tail to match driver ordering.
    assert (
        _normalize_detected_name("RTX 2000 Mobile Ada Generation")
        == "RTX 2000 Ada Generation Mobile"
    )


def test_static_bandwidth_compound_lspci_name():
    # Ported from amd.py (#68): compound lspci names resolve via segment
    # splitting, first matching segment wins, "RX " prefix retried for bare
    # segments.
    compound = "Navi 22 [Radeon RX 6700/6700 XT/6750 XT / 6800M/6850M XT]"
    bw = _static_bandwidth(compound)
    assert bw is not None
    assert bw > 0
    # The same answer flows through the public resolver.
    assert resolve_detected_bandwidth(compound, 12 * _GiB) == bw


# --- token-boundary matching -----------------------------------------------


def test_static_bandwidth_does_not_hijack_longer_model_tokens():
    # Short curated keys ("A100", "P100", "T4", "M4", "M5", "RX 6800", "RX 7600")
    # must not match inside longer model numbers or unrelated suffixes.
    cases = [
        ("NVIDIA RTX A1000", 6 * _GiB, 192.0),
        ("NVIDIA Quadro P1000", 4 * _GiB, 96.13),
        ("NVIDIA T400 4GB", 4 * _GiB, 80.0),
        ("NVIDIA Tesla M40 24GB", 24 * _GiB, 288.4),
        ("NVIDIA Quadro M4000", 8 * _GiB, 192.3),
        ("NVIDIA Quadro M5000", 8 * _GiB, 211.6),
        ("NVIDIA A800 SXM4 80GB", 80 * _GiB, 2040.0),
        ("NVIDIA H800 SXM5", 80 * _GiB, 3360.0),
        ("AMD Radeon RX 6800M", 12 * _GiB, 384.0),
        ("AMD Radeon RX 7600M", 8 * _GiB, 256.0),
    ]
    for name, vram, expected_bw in cases:
        assert _static_bandwidth(name) is None, name
        assert resolve_detected_bandwidth(name, vram) == expected_bw, name


def test_static_bandwidth_keeps_hyphenated_and_exact_datacenter_names():
    # Non-alphanumeric separators (spaces, hyphens) remain valid token boundaries.
    assert _static_bandwidth("NVIDIA A100-SXM4-40GB") == 1555.0
    assert _static_bandwidth("Tesla P100-PCIE-16GB") == 732.0
    assert _static_bandwidth("Tesla T4") == 320.0
    assert _static_bandwidth("NVIDIA L40S") == 864.0
    assert _static_bandwidth("Apple M4") == 120.0
    assert _static_bandwidth("Apple M5 Max") == 614.0


# --- curated values --------------------------------------------------------


def test_curated_bandwidth_agrees_with_dbgpu():
    # --gpu reads dbgpu and detection reads the curated table first, so a wrong
    # curated value gave a card two speeds: "RTX 5060" was 448 GB/s simulated
    # and 336 GB/s detected.
    db, index = _dbgpu_index()
    compared = 0
    off = {}
    for key, bandwidth in GPU_BANDWIDTH.items():
        for prefix in ("", "geforce ", "radeon "):
            canonical = index.get(f"{prefix}{key}".lower())
            expected = canonical and db[canonical].memory_bandwidth_gb_s
            if not expected:  # not in dbgpu, or an iGPU without memory of its own
                continue
            compared += 1
            if bandwidth != pytest.approx(expected, rel=0.05):
                off[key] = (bandwidth, expected)
    assert off == {}
    assert compared > 50


@pytest.mark.parametrize(
    "name, vram_gb, bandwidth",
    [
        # One driver name for two bus widths, told apart by the memory size.
        ("NVIDIA GeForce RTX 3080", 12, 912.4),
        ("NVIDIA GeForce RTX 3080", 10, 760.3),
        ("NVIDIA GeForce RTX 3060", 8, 240.0),
        ("NVIDIA GeForce RTX 3060", 12, 360.0),
        ("NVIDIA GeForce RTX 3050", 6, 168.0),
        ("NVIDIA GeForce RTX 3050", 8, 224.0),
        # The siblings keep their own values.
        ("NVIDIA GeForce RTX 3080 Ti", 12, 912.4),
        ("NVIDIA GeForce RTX 3060 Ti", 8, 448.0),
        ("NVIDIA GeForce RTX 3080 Laptop GPU", 8, 448.0),
        ("NVIDIA GeForce RTX 3050 6GB Laptop GPU", 6, 168.0),
        # lspci has one name for the three RX 9070 cards.
        ("Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]", 12, 432.0),
        ("Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]", 16, 640.0),
        ("AMD Radeon RX 9070 GRE", 12, 432.0),
        ("AMD Radeon RX 9070", 16, 640.0),
        # Names as listed in NVIDIA's Linux driver README.
        ("NVIDIA H100 PCIe", 80, 2000.0),
        ("NVIDIA H100 NVL", 94, 3900.0),
        ("NVIDIA H100 80GB HBM3", 80, 3350.0),
        ("NVIDIA A100-SXM4-80GB", 80, 2039.0),
        ("NVIDIA A100 80GB PCIe", 80, 1935.0),
        ("NVIDIA A100-PCIE-40GB", 40, 1555.0),
        ("Tesla P100-PCIE-12GB", 12, 549.0),
        ("Tesla P100-PCIE-16GB", 16, 732.0),
        ("NVIDIA GeForce RTX 5090 D v2", 24, 1344.0),
        ("NVIDIA GeForce RTX 5090 D", 32, 1792.0),
        ("GeForce GTX 780 Ti", 3, 336.0),
        ("Tesla M4", 4, 88.0),
    ],
)
def test_resolve_cards_that_share_a_name(name, vram_gb, bandwidth):
    assert resolve_detected_bandwidth(name, vram_gb * _GiB) == bandwidth


def test_resolve_shared_name_without_vram_keeps_the_curated_value():
    assert resolve_detected_bandwidth("NVIDIA GeForce RTX 3060") == 360.0
    assert resolve_detected_bandwidth("NVIDIA GeForce RTX 3060", 0) == 360.0
