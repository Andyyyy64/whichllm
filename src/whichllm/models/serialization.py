"""ModelInfo cache serialization helpers."""

from __future__ import annotations

from whichllm.models.parameters import (
    _normalize_param_count,
    _resolve_moe_active_params,
)
from whichllm.models.moe_fields import fill_moe_from_shape
from whichllm.models.shape import ModelShape
from whichllm.models.types import GGUFVariant, LookupFile, ModelInfo


def models_to_dicts(models: list[ModelInfo]) -> list[dict]:
    """Serialize models to dicts for caching."""
    from whichllm.engine.lookup import lazy_lookup_params

    result = []
    for m in models:
        # Split parts and table files matter only for a model with a lookup
        # table, so the rest of the index keeps its size.
        lookup = bool(m.gguf_variants and lazy_lookup_params(m))
        result.append(
            {
                "id": m.id,
                "family_id": m.family_id,
                "name": m.name,
                "parameter_count": m.parameter_count,
                "parameter_count_active": m.parameter_count_active,
                "architecture": m.architecture,
                "is_moe": m.is_moe,
                "context_length": m.context_length,
                "license": m.license,
                "published_at": m.published_at,
                "downloads": m.downloads,
                "likes": m.likes,
                "gguf_variants": [_variant_to_dict(v, lookup) for v in m.gguf_variants],
                "benchmark_scores": m.benchmark_scores,
                "base_model": m.base_model,
                "base_model_relation": m.base_model_relation,
                "tags": list(m.tags),
                "sliding_window": m.sliding_window,
                "sliding_window_global_ratio": m.sliding_window_global_ratio,
                "shape": m.shape.to_dict() if m.shape else None,
            }
        )
        # Only repositories with file sizes need their commit, to reuse them.
        if m.weight_bytes:
            result[-1]["weight_bytes"] = m.weight_bytes
        if m.sha and (m.gguf_variants or m.weight_bytes):
            result[-1]["sha"] = m.sha
        # Written (empty or not) for every model with a lookup table, so the
        # next build knows these sizes were read with the table files in mind.
        if lookup:
            result[-1]["lookup_files"] = [
                {"filename": f.filename, "file_size_bytes": f.file_size_bytes}
                for f in m.lookup_files
            ]
    return result


def _variant_to_dict(variant: GGUFVariant, with_parts: bool) -> dict:
    entry = {
        "filename": variant.filename,
        "quant_type": variant.quant_type,
        "file_size_bytes": variant.file_size_bytes,
        "is_estimated": variant.is_estimated,
    }
    if with_parts and variant.parts_missing:
        entry["parts_missing"] = True
    if with_parts and variant.part_bytes:
        entry["part_bytes"] = list(variant.part_bytes)
    return entry


def _part_bytes_from(value: object) -> tuple[int, ...]:
    if not isinstance(value, list) or not all(
        isinstance(n, int) and not isinstance(n, bool) for n in value
    ):
        return ()
    return tuple(value)


def _lookup_files_from(entries: object) -> tuple[LookupFile, ...]:
    if not isinstance(entries, list):
        return ()
    return tuple(
        LookupFile(e["filename"], e.get("file_size_bytes"))
        for e in entries
        if isinstance(e, dict) and isinstance(e.get("filename"), str)
    )


def dicts_to_models(data: list[dict]) -> list[ModelInfo]:
    """Deserialize models from cached dicts."""
    models = []
    for d in data:
        base_model = d.get("base_model")
        param_count = _normalize_param_count(
            d["parameter_count"],
            d["id"],
            base_model,
        )
        active_params = _resolve_moe_active_params(
            param_count,
            d["id"],
            base_model,
            d.get("name"),
            d.get("architecture"),
        )
        if active_params is None:
            active_params = d.get("parameter_count_active")
        models.append(
            ModelInfo(
                id=d["id"],
                family_id=d.get("family_id", d["id"]),
                name=d["name"],
                parameter_count=param_count,
                parameter_count_active=active_params,
                architecture=d.get("architecture", ""),
                is_moe=d.get("is_moe", False) or active_params is not None,
                context_length=d.get("context_length"),
                license=d.get("license"),
                published_at=d.get("published_at"),
                downloads=d.get("downloads", 0),
                likes=d.get("likes", 0),
                gguf_variants=[
                    GGUFVariant(
                        filename=v["filename"],
                        quant_type=v["quant_type"],
                        file_size_bytes=v["file_size_bytes"],
                        is_estimated=v.get("is_estimated", False),
                        parts_missing=bool(v.get("parts_missing", False)),
                        part_bytes=_part_bytes_from(v.get("part_bytes")),
                    )
                    for v in d.get("gguf_variants", [])
                ],
                benchmark_scores=d.get("benchmark_scores", {}),
                base_model=base_model,
                base_model_relation=d.get("base_model_relation"),
                tags=tuple(d.get("tags", [])),
                sliding_window=d.get("sliding_window"),
                sliding_window_global_ratio=d.get("sliding_window_global_ratio"),
                shape=ModelShape.from_dict(d.get("shape")),
                sha=d.get("sha"),
                weight_bytes=d.get("weight_bytes"),
                lookup_files=_lookup_files_from(d.get("lookup_files")),
            )
        )
        fill_moe_from_shape(models[-1])
    return models
