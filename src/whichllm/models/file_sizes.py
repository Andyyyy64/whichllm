"""Real file sizes for the index.

The Hub's model list names a repository's files but not their sizes, so GGUF
variants and pre-quantized checkpoints are estimated from the parameter count.
That runs low for models with a large vocabulary or mixed-precision quants
(unsloth's Qwen3.5-2B Q4_K_M was estimated at 1.06 GB and is 1.28 GB) and by
more than half for NVFP4 repos, whose reported count leaves out most of the
packed weights (nvidia's Qwen3.6-35B-A3B-NVFP4 was estimated at 10.5 GB and is
23.4 GB). The index build reads the real sizes from the model detail endpoint
(``blobs=true``). It reuses the previous index's sizes while a repository's
commit is unchanged, and fetches at most ``MAX_SIZE_REQUESTS`` repositories per
build to stay inside the Hub's rate limit (500 API calls per 5 minutes without a
token). Models with a lookup table go first, because their estimates are the
furthest off, then the most downloaded. Once the Hub answers 429 it stops
asking. The rest keep their estimates until a later build.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass

import httpx

from whichllm.engine.quantization import infer_non_gguf_quant_type
from whichllm.models.gguf import (
    NO_LOOKUP_TABLE_RE,
    _extract_gguf_variants,
    extract_lookup_files,
    holds_no_whole_model,
)
from whichllm.models.hf import _hf_api_url, _hf_headers
from whichllm.models.http import get_with_retries
from whichllm.models.types import LookupFile, ModelInfo

logger = logging.getLogger(__name__)

MAX_SIZE_REQUESTS = 300
_CONCURRENCY = 4
_PICKLE_WEIGHTS_RE = re.compile(r"pytorch_model.*\.bin")


@dataclass
class SizeReport:
    reused: int = 0
    fetched: int = 0
    failed: int = 0
    # Repositories past the per-build cap; they keep their estimates.
    pending: int = 0
    # Repositories left out because their files are too small to be a model.
    dropped: int = 0


def is_quantized_checkpoint(model: ModelInfo) -> bool:
    """A non-GGUF repo whose size the parameter count does not give."""
    if model.gguf_variants:
        return False
    return model.base_model_relation == "quantized" or (
        infer_non_gguf_quant_type(model.id) not in ("FP16", "BF16")
    )


def _needs_size(model: ModelInfo) -> bool:
    if model.gguf_variants:
        return any(v.is_estimated for v in model.gguf_variants)
    return is_quantized_checkpoint(model) and not model.weight_bytes


def _count_table_in_estimates(model: ModelInfo) -> None:
    """Add the lookup table to estimates made from the size in a name.

    "Qwen4-35B-Alembic-v2" says 35B, and the 20.5B table comes on top of that:
    its Q4_K_XL was estimated at 22 GB and is 37 GB. Readers of the index take
    a table that stays on disk off the file's size, so without it they booked
    10 GB for 22 GB of weights and ranked the upload first on 6 GB GPUs. A
    count read from the file's metadata already matches what the file holds,
    and files that ship their table apart keep their estimates.
    """
    from whichllm.engine.lookup import (
        MIN_TABLE_BYTES_PER_PARAM,
        counts_lookup_table,
        lazy_lookup_params,
        metadata_counts_table,
    )

    params = lazy_lookup_params(model)
    if not params or model.lookup_files:
        return
    if metadata_counts_table(model) is not None or counts_lookup_table(model):
        return
    for variant in model.gguf_variants:
        if not variant.is_estimated or variant.parts_missing:
            continue
        if NO_LOOKUP_TABLE_RE.search(variant.filename):
            continue
        per_param = variant.file_size_bytes / model.parameter_count
        variant.file_size_bytes += int(
            params * max(per_param, MIN_TABLE_BYTES_PER_PARAM)
        )


def _lookup_parts_unread(model: ModelInfo, prior: dict) -> bool:
    """True for a model with a lookup table whose sizes predate table files.

    Indexes before 0.6.10 kept neither the last part of a split file nor the
    repository's table files, so such an entry is read once more.
    """
    from whichllm.engine.lookup import lazy_lookup_params

    return bool(
        model.gguf_variants
        and lazy_lookup_params(model)
        and "lookup_files" not in prior
    )


def _reuse(model: ModelInfo, prior: dict) -> bool:
    """Copy sizes from the previous index's entry for this repo, if they fit."""
    if not model.gguf_variants:
        model.weight_bytes = prior.get("weight_bytes") or None
        return model.weight_bytes is not None
    variants = prior.get("gguf_variants") or []
    if not variants or any(v.get("is_estimated") for v in variants):
        return False
    sizes = {v["filename"]: v for v in variants}
    if not all(v.filename in sizes for v in model.gguf_variants):
        return False
    for variant in model.gguf_variants:
        prior_variant = sizes[variant.filename]
        variant.file_size_bytes = prior_variant["file_size_bytes"]
        variant.is_estimated = False
        parts = prior_variant.get("part_bytes")
        variant.part_bytes = tuple(parts) if isinstance(parts, list) else ()
    table_sizes = {
        f.get("filename"): f.get("file_size_bytes")
        for f in prior.get("lookup_files") or []
        if isinstance(f, dict)
    }
    model.lookup_files = tuple(
        LookupFile(f.filename, f.file_size_bytes or table_sizes.get(f.filename))
        for f in model.lookup_files
    )
    return True


def _checkpoint_bytes(data: dict) -> int:
    """Size of a checkpoint's weights: root safetensors, else pickle shards.

    Mistral repos carry the weights twice, as ``consolidated.safetensors`` and
    as Hugging Face shards, so the shards win when both exist.
    """
    sizes = {
        sib.get("rfilename", ""): sib.get("size")
        for sib in data.get("siblings") or []
        if isinstance(sib.get("size"), int)
    }
    root = {name: size for name, size in sizes.items() if "/" not in name}
    safetensors = {n: s for n, s in root.items() if n.endswith(".safetensors")}
    shards = {n: s for n, s in safetensors.items() if not n.startswith("consolidated")}
    pickle = (s for n, s in root.items() if _PICKLE_WEIGHTS_RE.fullmatch(n))
    return sum((shards or safetensors).values()) or sum(pickle)


def _apply_sizes(model: ModelInfo, data: dict) -> bool:
    if model.gguf_variants:
        variants = _extract_gguf_variants(data, model.parameter_count)
        # Without variants, the files the names gave a quant for were heads or
        # drafts, and the model has a name that gives none.
        if any(v.is_estimated for v in variants):
            return False
        model.gguf_variants = variants
        model.lookup_files = extract_lookup_files(data)
        return True
    model.weight_bytes = _checkpoint_bytes(data) or None
    return model.weight_bytes is not None


async def fill_file_sizes(
    models: list[ModelInfo],
    previous: dict | None = None,
    *,
    max_requests: int = MAX_SIZE_REQUESTS,
) -> SizeReport:
    """Replace estimated sizes with the files' real sizes, in place.

    A repository whose GGUFs turn out too small to be the model, such as a LoRA
    published as "IQ3_S", is taken out of ``models``.
    """
    report = await _read_file_sizes(models, previous, max_requests)
    for model in models:
        _count_table_in_estimates(model)
    return report


async def _read_file_sizes(
    models: list[ModelInfo], previous: dict | None, max_requests: int
) -> SizeReport:
    from whichllm.engine.lookup import lazy_lookup_params

    report = SizeReport()
    known = {m["id"]: m for m in (previous or {}).get("models", []) if m.get("sha")}
    todo: list[ModelInfo] = []
    for model in models:
        if not _needs_size(model):
            continue
        prior = known.get(model.id)
        if (
            prior
            and model.sha == prior["sha"]
            and not _lookup_parts_unread(model, prior)
            and _reuse(model, prior)
        ):
            report.reused += 1
        else:
            todo.append(model)
    todo.sort(key=lambda m: (not lazy_lookup_params(m), -m.downloads))
    report.pending = max(0, len(todo) - max_requests)
    todo = todo[:max_requests]
    if not todo:
        return report

    semaphore = asyncio.Semaphore(_CONCURRENCY)
    rate_limited = False
    dropped: set[str] = set()
    async with httpx.AsyncClient(
        timeout=30.0, follow_redirects=True, headers=_hf_headers()
    ) as client:

        async def fill(model: ModelInfo) -> None:
            nonlocal rate_limited
            async with semaphore:
                if rate_limited:
                    report.pending += 1
                    return
                try:
                    resp = await get_with_retries(
                        client,
                        _hf_api_url(f"models/{model.id}"),
                        params={"blobs": "true"},
                    )
                    if resp.status_code == 429:
                        rate_limited = True
                        report.pending += 1
                        return
                    resp.raise_for_status()
                    data = resp.json()
                except (httpx.HTTPError, ValueError) as exc:
                    logger.debug("File sizes for %s failed: %s", model.id, exc)
                    report.failed += 1
                    return
            if model.gguf_variants and holds_no_whole_model(
                data, model.parameter_count
            ):
                dropped.add(model.id)
                return
            if not _apply_sizes(model, data):
                report.failed += 1
                return
            if isinstance(data.get("sha"), str):
                model.sha = data["sha"]
            report.fetched += 1

        await asyncio.gather(*(fill(model) for model in todo))
    if dropped:
        models[:] = [model for model in models if model.id not in dropped]
        report.dropped = len(dropped)
    return report
