"""Machine-readable JSON output for ranking, plan, and upgrade surfaces."""

from __future__ import annotations

import json

from dataclasses import asdict

from whichllm.engine.context import model_context_limit
from whichllm.engine.multi_gpu import DevicePlacement
from whichllm.engine.quantization import effective_quant_type, estimate_weight_bytes
from whichllm.engine.recipe import build_recipe, build_server_recipe
from whichllm.engine.types import CompatibilityResult
from whichllm.hardware.types import HardwareInfo
from whichllm.models.types import GGUFVariant, ModelInfo
from whichllm.output import _console
from whichllm.output.upgrade import _summarize_row


def _placement_rows(
    devices: tuple[DevicePlacement, ...] | list[DevicePlacement] | None,
) -> list[dict[str, object]] | None:
    """Serialize a per-device layer split for JSON consumers."""
    if not devices:
        return None
    return [asdict(device) for device in devices]


def _placement_json(result: CompatibilityResult) -> dict | None:
    placement = result.placement
    if placement is None:
        return None
    return {
        "kind": placement.kind,
        "gpu_weight_bytes": placement.gpu_weight_bytes,
        "cpu_weight_bytes": placement.cpu_weight_bytes,
        "n_cpu_moe": placement.n_cpu_moe,
        "n_gpu_layers": placement.n_gpu_layers,
        "num_layers": placement.num_layers,
        "devices": _placement_rows(placement.devices),
    }


def _recipe_json(
    result: CompatibilityResult, context_length: int | None
) -> dict | None:
    if context_length is None:
        return None
    if result.pack_launch:
        # A fixed-model engine starts its own pack; llama.cpp, LM Studio and
        # Ollama recipes do not apply.
        return {
            "gguf_repo": result.artifact_model.id if result.artifact_model else None,
            "quant": effective_quant_type(result.model, result.gguf_variant),
            "llama_cpp": None,
            "lm_studio": None,
            "ollama": None,
            "notes": [],
            "engine": result.engine,
            "command": result.pack_launch,
        }
    recipe = build_recipe(result, context_length)
    if recipe is not None:
        return asdict(recipe)
    server = build_server_recipe(result)
    if server is None:
        return None
    # vLLM and SGLang serve the repository's own weights; the GGUF recipes do
    # not apply.
    return {
        "gguf_repo": None,
        "quant": server.weights,
        "llama_cpp": None,
        "lm_studio": None,
        "ollama": None,
        "notes": list(server.notes),
        "engine": server.engine,
        "command": server.command,
    }


def hardware_json(hardware: HardwareInfo) -> dict:
    """The ``hardware`` object of every JSON output."""
    return {
        "gpus": [
            {
                "name": g.name,
                "vendor": g.vendor,
                "vram_bytes": g.vram_bytes,
                "usable_vram_bytes": g.usable_vram_bytes,
                "memory_bandwidth_gbps": g.memory_bandwidth_gbps,
                "shared_memory": g.shared_memory,
                "pcie_generation": g.pcie_generation,
                "pcie_lanes": g.pcie_lanes,
                "detected_by": g.detected_by,
            }
            for g in hardware.gpus
        ],
        "cpu": hardware.cpu_name,
        "cpu_cores": hardware.cpu_cores,
        "ram_bytes": hardware.ram_bytes,
        "ram_available_bytes": hardware.ram_available_bytes,
        "ram_budget_bytes": hardware.ram_budget_bytes,
        "ram_bandwidth_gbps": hardware.ram_bandwidth_gbps,
        "ram_bandwidth_source": hardware.ram_bandwidth_source,
        "ram_bandwidth_measured_gbps": hardware.ram_bandwidth_measured_gbps,
        "disk_free_bytes": hardware.disk_free_bytes,
        "disk_path": hardware.disk_path,
        "disk_ignored": hardware.disk_ignored,
        "budget_notes": hardware.budget_notes,
        "os": hardware.os,
    }


def display_hardware_json(hardware: HardwareInfo) -> None:
    """Output ``whichllm hardware`` as JSON."""
    output = {"hardware": hardware_json(hardware)}
    _console.console.print_json(json.dumps(output, ensure_ascii=False))


def _pack_json(result: CompatibilityResult) -> dict | None:
    """The fixed-model engine pack a row runs from, or None for other rows."""
    if not result.pack_launch:
        return None
    docs = result.pack_docs_speed
    return {
        "name": result.pack_name,
        "tier": result.pack_tier,
        "docs_tok_per_sec": docs[0] if docs else None,
        "docs_hardware": docs[1] if docs else None,
    }


def _alternatives_json(result: CompatibilityResult) -> list[dict]:
    return [
        {
            "engine": a.engine,
            "pack": a.pack_name,
            "command": a.launch,
            "docs_tok_per_sec": a.docs_speed[0] if a.docs_speed else None,
            "docs_hardware": a.docs_speed[1] if a.docs_speed else None,
        }
        for a in result.engine_alternatives
    ]


def display_json(
    results: list[CompatibilityResult],
    hardware: HardwareInfo,
    context_length: int | None = None,
    data: dict | None = None,
) -> None:
    """Output ranking results as JSON.

    ``data`` says where the scores came from: the index's build time and its
    benchmark sources, or a live fetch. A row that runs with a fixed-model
    engine carries its ``pack``, and its recipe is the engine's own command.
    """
    output = {
        "hardware": hardware_json(hardware),
        "models": [
            {
                "rank": i,
                "model_id": r.model.id,
                "artifact_repo_id": r.artifact_model.id if r.artifact_model else None,
                "artifact_filename": (
                    r.artifact_variant.filename if r.artifact_variant else None
                ),
                "local_match": r.local_path is not None,
                "local_path": r.local_path,
                "parameter_count": r.model.parameter_count,
                "published_at": r.model.published_at,
                "downloads": r.model.downloads,
                "quant_type": effective_quant_type(r.model, r.gguf_variant),
                "file_size_bytes": (
                    r.gguf_variant.file_size_bytes
                    if r.gguf_variant
                    else estimate_weight_bytes(r.model, None)
                ),
                "vram_required_bytes": r.vram_required_bytes,
                "vram_available_bytes": r.vram_available_bytes,
                "uses_multi_gpu": r.uses_multi_gpu,
                "multi_gpu_effective_vram_bytes": r.multi_gpu_effective_vram_bytes,
                "tensor_parallel_size": r.tensor_parallel_size,
                "paged_experts_resident": r.paged_experts_resident,
                "estimated_tok_per_sec": r.estimated_tok_per_sec,
                "speed_confidence": r.speed_confidence,
                "speed_range_tok_per_sec": (
                    list(r.speed_range_tok_per_sec)
                    if r.speed_range_tok_per_sec
                    else None
                ),
                "speed_notes": r.speed_notes,
                "quality_score": round(r.quality_score, 2),
                "benchmark_status": r.benchmark_status,
                "benchmark_source": r.benchmark_source,
                "benchmark_confidence": round(r.benchmark_confidence, 2),
                "benchmark_basis": r.benchmark_basis,
                "older_generations": list(r.older_generations),
                "fit_type": r.fit_type,
                "context_length": model_context_limit(r.model),
                "max_context_tokens": r.max_context_tokens,
                "placement": _placement_json(r),
                "engine": r.engine,
                "engines": list(r.engines),
                "engine_installed": r.engine_installed,
                "pack": _pack_json(r),
                "engine_alternatives": _alternatives_json(r),
                "recipe": _recipe_json(r, context_length),
                "can_run": r.can_run,
                "warnings": r.warnings,
                "license": r.model.license,
            }
            for i, r in enumerate(results, 1)
        ],
    }
    if data is not None:
        output["data"] = data
    _console.console.print_json(json.dumps(output, ensure_ascii=False))


def display_plan_json(
    model: ModelInfo,
    context_length: int,
    target_quant: str,
    rental: dict | None = None,
) -> None:
    """Output plan results as JSON, with a ``rental`` object for ``--rent``."""
    from whichllm.constants import (
        GPU_BANDWIDTH,
        DEFAULT_BYTES_PER_WEIGHT,
        QUANT_BYTES_PER_WEIGHT,
        QUANT_QUALITY_PENALTY,
    )
    from whichllm.engine.performance import estimate_tok_per_sec
    from whichllm.engine.vram import estimate_vram
    from whichllm.hardware.types import GPUInfo

    _GiB = 1024**3

    quant_levels = ["Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"]
    vram_by_quant = {}
    for qt in quant_levels:
        bpw = QUANT_BYTES_PER_WEIGHT.get(qt)
        if bpw is None:
            continue
        fake_size = int(model.parameter_count * bpw)
        fake_variant = GGUFVariant(
            filename="", quant_type=qt, file_size_bytes=fake_size
        )
        vram_bytes = estimate_vram(model, fake_variant, context_length)
        vram_by_quant[qt] = {
            "vram_bytes": vram_bytes,
            "quality_loss": QUANT_QUALITY_PENALTY.get(qt, 0.0),
        }

    target_vram = vram_by_quant.get(target_quant.upper(), {}).get("vram_bytes", 0)
    if target_vram == 0:
        bpw = QUANT_BYTES_PER_WEIGHT.get(target_quant.upper(), DEFAULT_BYTES_PER_WEIGHT)
        fake_size = int(model.parameter_count * bpw)
        fake_variant = GGUFVariant(
            filename="", quant_type=target_quant, file_size_bytes=fake_size
        )
        target_vram = estimate_vram(model, fake_variant, context_length)

    _PLAN_GPUS: list[tuple[str, int]] = [
        ("RTX 4060", 8),
        ("RTX 3060", 12),
        ("RTX 4070", 12),
        ("RTX 4080", 16),
        ("RTX 4090", 24),
        ("RX 7900 XTX", 24),
        ("RTX 5090", 32),
        ("A100 40GB", 40),
        ("L40S", 48),
        ("A100 80GB", 80),
        ("H100", 80),
        ("H200", 141),
    ]

    bpw = QUANT_BYTES_PER_WEIGHT.get(target_quant.upper(), DEFAULT_BYTES_PER_WEIGHT)
    fake_size = int(model.parameter_count * bpw)
    fake_variant = GGUFVariant(
        filename="", quant_type=target_quant, file_size_bytes=fake_size
    )

    gpus = []
    for gpu_name, vram_gb in _PLAN_GPUS:
        vram_bytes = int(vram_gb * _GiB)
        bandwidth = GPU_BANDWIDTH.get(gpu_name)
        gpu_info = GPUInfo(
            name=gpu_name,
            vendor="nvidia",
            vram_bytes=vram_bytes,
            memory_bandwidth_gbps=bandwidth,
        )
        if vram_bytes >= target_vram:
            fit_type = "full_gpu"
        elif vram_bytes >= target_vram * 0.4:
            fit_type = "partial_offload"
        else:
            fit_type = "too_small"

        speed = None
        if fit_type != "too_small" and bandwidth:
            speed = round(
                estimate_tok_per_sec(model, fake_variant, gpu_info, fit_type), 1
            )

        gpus.append(
            {
                "name": gpu_name,
                "vram_gb": vram_gb,
                "fit_type": fit_type,
                "estimated_tok_per_sec": speed,
            }
        )

    output = {
        "model": {
            "id": model.id,
            "parameter_count": model.parameter_count,
            "architecture": model.architecture,
            "context_length": model.context_length,
            "license": model.license,
        },
        "target_quant": target_quant,
        "context_length": context_length,
        "vram_by_quant": vram_by_quant,
        "gpu_compatibility": gpus,
    }
    if rental is not None:
        output["rental"] = rental
    _console.console.print_json(json.dumps(output, ensure_ascii=False))


def display_upgrade_json(
    current_hw: HardwareInfo,
    current_results: list,
    target_results: list[tuple[str, HardwareInfo, list]],
) -> None:
    """Emit the upgrade comparison as JSON for scripting."""
    current_row = _summarize_row("Current", current_hw, current_results)
    rows = []
    for name, hw, res in target_results:
        row = _summarize_row(name, hw, res)
        row["delta_quality"] = row["top_quality"] - current_row["top_quality"]
        row["delta_tok_s"] = row["top_tok_s"] - current_row["top_tok_s"]
        rows.append(row)
    _console.console.print_json(
        json.dumps(
            {"current": current_row, "targets": rows},
            ensure_ascii=False,
        )
    )
