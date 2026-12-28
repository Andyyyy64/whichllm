"""Parse HuggingFace API model payloads into ModelInfo objects."""

from __future__ import annotations

import re
import statistics

from whichllm.models.gguf import _extract_gguf_variants, extract_lookup_files
from whichllm.models.parameters import (
    _AUTHORITATIVE_PARAM_COUNTS,
    _KNOWN_PARAM_COUNTS,
    _extract_size_hint_from_id,
    _lookup_curated_count,
    _normalize_param_count,
    _resolve_moe_active_params,
)
from whichllm.models.sliding_window import _resolve_sliding_window
from whichllm.models.types import ModelInfo

_GENERAL_EVAL_KEYWORDS = (
    "mmlu",
    "gpqa",
    "gsm8k",
    "hellaswag",
    "arc",
    "bbh",
    "ifeval",
    "truthfulqa",
    "ceval",
    "cmmlu",
)


def _extract_published_at(data: dict) -> str | None:
    """Extract the best published timestamp candidate from an API response."""
    created = data.get("createdAt")
    if isinstance(created, str) and created:
        return created
    modified = data.get("lastModified")
    if isinstance(modified, str) and modified:
        return modified
    return None


def _normalize_eval_value(raw: object) -> float | None:
    """Convert eval value to a comparable 0-100 score."""
    if not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    if value <= 0:
        return None
    if value <= 1.0:
        value *= 100.0
    if value > 100.0:
        return None
    return value


def _is_general_eval_entry(entry: dict) -> bool:
    """Keep eval entries that are broadly useful for general chat quality."""
    data = entry.get("data")
    if not isinstance(data, dict):
        return False

    notes = str(data.get("notes", "")).lower()
    if "with tools" in notes:
        return False

    dataset = data.get("dataset")
    dataset_id = ""
    task_id = ""
    if isinstance(dataset, dict):
        dataset_id = str(dataset.get("id", "")).lower()
        task_id = str(dataset.get("task_id", "")).lower()
    filename = str(entry.get("filename", "")).lower()

    return any(
        k in dataset_id or k in task_id or k in filename for k in _GENERAL_EVAL_KEYWORDS
    )


def _extract_hf_eval_score(data: dict) -> float | None:
    """Extract conservative aggregate score from HF evalResults."""
    eval_results = data.get("evalResults")
    if not isinstance(eval_results, list) or not eval_results:
        return None

    values: list[float] = []
    for entry in eval_results:
        if not isinstance(entry, dict):
            continue
        if not _is_general_eval_entry(entry):
            continue
        data_obj = entry.get("data")
        if not isinstance(data_obj, dict):
            continue
        normalized = _normalize_eval_value(data_obj.get("value"))
        if normalized is not None:
            values.append(normalized)

    if not values:
        return None
    return round(statistics.median(values), 1)


def _extract_param_count(model_data: dict) -> int:
    """Extract parameter count from model data.

    Resolution order:
      1. authoritative model-card overrides for known mixed-precision MoEs
      2. safetensors metadata
      3. gguf metadata
      4. config estimate
      5. curated known counts
      6. name-based size hint

    Returns 0 if none of the above succeed.
    """
    model_id = model_data.get("id", "") or ""
    authoritative = _lookup_curated_count(_AUTHORITATIVE_PARAM_COUNTS, model_id)
    if authoritative and authoritative > 0:
        return authoritative

    safetensors = model_data.get("safetensors")
    if safetensors and isinstance(safetensors, dict):
        params = safetensors.get("total")
        if params:
            return int(params)
        parameters = safetensors.get("parameters")
        if isinstance(parameters, dict):
            total = sum(parameters.values())
            if total > 0:
                return total

    gguf_meta = model_data.get("gguf", {}) or {}
    if isinstance(gguf_meta, dict):
        total = gguf_meta.get("total")
        if total and total > 0:
            return int(total)

    config = model_data.get("config", {}) or {}
    hidden = config.get("hidden_size", 0)
    layers = config.get("num_hidden_layers", 0)
    vocab = config.get("vocab_size", 0)
    if hidden and layers and vocab:
        return 12 * layers * hidden * hidden + vocab * hidden * 2

    known = _lookup_curated_count(_KNOWN_PARAM_COUNTS, model_id)
    if known and known > 0:
        return known
    name_hint = _extract_size_hint_from_id(model_id)
    if name_hint and name_hint > 0:
        return name_hint

    return 0


def _extract_architecture(config: dict) -> str:
    """Extract architecture string from config."""
    arch_list = config.get("architectures", [])
    if arch_list:
        arch = arch_list[0].lower()
        for name in [
            "llama",
            "qwen2",
            "mistral",
            "mixtral",
            "gemma",
            "phi",
            "starcoder",
            "command",
            "deepseek",
        ]:
            if name in arch:
                return name
        return arch.replace("forcausallm", "").replace("forconditionalgeneration", "")
    model_type = config.get("model_type", "")
    return model_type.lower()


def _extract_base_model(card_data: dict) -> str | None:
    base_model_raw = card_data.get("base_model")
    if isinstance(base_model_raw, str):
        return base_model_raw
    if isinstance(base_model_raw, list) and base_model_raw:
        return base_model_raw[0]
    return None


def _extract_base_model_relation(tags: object, base_model: str | None) -> str | None:
    """Return the Hugging Face relation attached to the selected base model."""
    if not base_model or not isinstance(tags, (list, tuple)):
        return None

    expected_model = base_model.casefold()
    for tag in tags:
        if not isinstance(tag, str):
            continue
        parts = tag.split(":", 2)
        if (
            len(parts) == 3
            and parts[0].casefold() == "base_model"
            and parts[2].casefold() == expected_model
        ):
            return parts[1].casefold()
    return None


def _resolve_active_params(
    config: dict,
    param_count: int,
    model_id: str,
    base_model: str | None,
) -> tuple[bool, int | None]:
    num_experts = 0
    for k in (
        "num_local_experts",
        "num_experts",
        "n_routed_experts",
        "moe_num_experts",
        "num_moe_experts",
        "n_local_experts",
    ):
        v = config.get(k, 0)
        if isinstance(v, int) and v > num_experts:
            num_experts = v

    experts_per_tok = 0
    for k in (
        "num_experts_per_tok",
        "moe_topk",
        "moe_top_k",
        "num_experts_per_token",
        "top_k",
    ):
        v = config.get(k, 0)
        if isinstance(v, int) and v > experts_per_tok:
            experts_per_tok = v

    known_moe_active = _resolve_moe_active_params(param_count, model_id, base_model)
    is_moe = num_experts > 0 or known_moe_active is not None
    active_params = None
    if is_moe:
        if known_moe_active is not None:
            active_params = known_moe_active
        elif num_experts > 0:
            ept = experts_per_tok if experts_per_tok > 0 else 2
            active_ratio = ept / num_experts
            expert_fraction = 0.6
            active_params = int(
                param_count * (1 - expert_fraction + expert_fraction * active_ratio)
            )
    return is_moe, active_params


# Strata's own pack layout: experts and dense weights in pack/*.bin, which
# only Strata reads.
_STRATA_PACK_RE = re.compile(r"(^|/)pack/experts\.bin$")
# A GGUF cut with split(1) loads nowhere until it is joined again.
_RAW_GGUF_PART_RE = re.compile(r"\.gguf\.part-?\d+$")
# Strata keeps pieces of a model (its n-gram table, the dense weights, the
# token embeddings) in GGUFs of its own architecture, which llama.cpp does not
# load.
_STRATA_GGUF_ARCH_RE = re.compile(r"^strata\b", re.IGNORECASE)


def _engine_only(data: dict) -> bool:
    """True when the repo's weights are in a layout no general runner loads.

    A GGUF next to a Strata pack is still a GGUF, so a repo with both stays,
    unless the GGUFs are Strata's own pieces. Plain GGUFs next to raw split
    parts are the drafts and projectors of the model in the parts.
    """
    gguf = data.get("gguf")
    architecture = gguf.get("architecture") if isinstance(gguf, dict) else None
    if isinstance(architecture, str) and _STRATA_GGUF_ARCH_RE.match(architecture):
        return True
    names = [
        sib.get("rfilename", "")
        for sib in data.get("siblings") or []
        if isinstance(sib, dict)
    ]
    if any(_RAW_GGUF_PART_RE.search(name) for name in names):
        return True
    return any(_STRATA_PACK_RE.search(name) for name in names) and not any(
        name.endswith((".gguf", ".safetensors")) for name in names
    )


# Weights only their own engine reads, none of which whichllm has a card for.
_OTHER_ENGINE_TAGS = frozenset(
    {"exl2", "exl3", "exllamav2", "exllamav3", "trellis", "basalt"}
)
# Formats inside a GGUF that llama.cpp can't read (kaitchup's, for kaiLLM).
_OTHER_ENGINE_GGUF_TAGS = frozenset({"kaiptq"})
_HF_WEIGHTS_RE = re.compile(
    r"(?!adapter_)[^/]+\.safetensors|consolidated[^/]*\.pth"
    r"|pytorch_model[^/]*\.bin|(?:model|pytorch_model)[^/]*\.index\.json"
)
_HF_CONFIGS = frozenset({"config.json", "params.json"})
# llama.cpp converts a LoRA to one of these, whatever the model it goes with.
_ADAPTER_QUANTS = frozenset({"F32", "F16", "BF16", "Q8_0"})
_MAX_ADAPTER_SHARE = 0.02


def _is_adapter(model: ModelInfo, data: dict) -> bool:
    """True when the GGUFs are a LoRA or steering vectors for another model.

    The Hub's total is that of the first GGUF, and a LoRA can sit next to the
    merged model (abdfaith84's Mimar), so a file at a quant no LoRA has keeps
    the repository in.
    """
    gguf = data.get("gguf")
    total = gguf.get("total") if isinstance(gguf, dict) else None
    return bool(
        model.base_model_relation == "adapter"
        and isinstance(total, int)
        and 0 < total < model.parameter_count * _MAX_ADAPTER_SHARE
        and all(v.quant_type in _ADAPTER_QUANTS for v in model.gguf_variants)
    )


def _holds_a_model(model: ModelInfo, data: dict) -> bool:
    """False when no engine whichllm knows could load anything in the repo.

    The size of such a repository comes from its name, so a 100 MB LoRA for
    Qwen4-35B-A3B would rank as the 35B model itself.
    """
    names = [
        sib.get("rfilename", "")
        for sib in data.get("siblings") or []
        if isinstance(sib, dict)
    ]
    if not names:
        return True
    tags = {tag.casefold() for tag in model.tags}
    if tags & _OTHER_ENGINE_GGUF_TAGS or _is_adapter(model, data):
        return False
    if model.gguf_variants:
        return True
    if tags & _OTHER_ENGINE_TAGS:
        return False
    if _HF_CONFIGS & set(names) and any(_HF_WEIGHTS_RE.fullmatch(n) for n in names):
        return True
    # A GGUF whose name gives no quant is still a model, unless all the
    # repository has besides is an adapter.
    return "adapter_config.json" not in names and any(
        name.endswith(".gguf") for name in names
    )


def parse_catalog_model(data: dict) -> ModelInfo | None:
    """Parse a repository for the catalog, or None when it is not a model."""
    model = _parse_model(data)
    return model if model and _holds_a_model(model, data) else None


def _parse_model(data: dict) -> ModelInfo | None:
    """Parse HF API response into ModelInfo."""
    model_id = data.get("id", "")
    if not model_id:
        return None
    # The engines that read these are cards with their own packs; as a row
    # of the ranking they would be weights nothing here can load.
    if _engine_only(data):
        return None

    config = data.get("config", {}) or {}
    card_data = data.get("cardData", {}) or {}
    base_model = _extract_base_model(card_data)
    raw_tags = data.get("tags")
    tags = (
        tuple(tag for tag in raw_tags if isinstance(tag, str))
        if isinstance(raw_tags, list)
        else ()
    )
    base_model_relation = _extract_base_model_relation(tags, base_model)

    param_count = _extract_param_count(data)
    param_count = _normalize_param_count(param_count, model_id, base_model)
    if param_count == 0:
        return None

    is_moe, active_params = _resolve_active_params(
        config, param_count, model_id, base_model
    )
    gguf_variants = _extract_gguf_variants(data, param_count)

    architecture = _extract_architecture(config)
    gguf_meta = data.get("gguf", {}) or {}
    if not architecture and isinstance(gguf_meta, dict):
        architecture = gguf_meta.get("architecture", "")

    context_length = config.get("max_position_embeddings") or config.get(
        "max_sequence_length"
    )
    if not context_length and isinstance(gguf_meta, dict):
        context_length = gguf_meta.get("context_length")

    gguf_arch = gguf_meta.get("architecture") if isinstance(gguf_meta, dict) else None
    sliding_window, swa_global_ratio = _resolve_sliding_window(
        config, model_id, gguf_arch
    )

    benchmark_scores: dict[str, float] = {}
    eval_score = _extract_hf_eval_score(data)
    if eval_score is not None:
        benchmark_scores["hf_eval"] = eval_score

    return ModelInfo(
        id=model_id,
        family_id=model_id,
        name=model_id.split("/")[-1],
        parameter_count=param_count,
        parameter_count_active=active_params,
        architecture=architecture,
        is_moe=is_moe,
        context_length=context_length,
        license=card_data.get("license"),
        published_at=_extract_published_at(data),
        downloads=data.get("downloads", 0),
        likes=data.get("likes", 0),
        gguf_variants=gguf_variants,
        benchmark_scores=benchmark_scores,
        base_model=base_model,
        base_model_relation=base_model_relation,
        tags=tags,
        sliding_window=sliding_window,
        sliding_window_global_ratio=swa_global_ratio,
        sha=data["sha"] if isinstance(data.get("sha"), str) else None,
        lookup_files=extract_lookup_files(data) if gguf_variants else (),
    )
