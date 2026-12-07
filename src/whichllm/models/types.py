from __future__ import annotations

from dataclasses import dataclass, field

from whichllm.models.shape import ModelShape


@dataclass
class GGUFVariant:
    filename: str
    quant_type: str  # "Q4_K_M", "Q8_0" etc
    file_size_bytes: int
    is_estimated: bool = False
    # The upload this file must come from, when an official repo's row takes
    # one particular upload's file instead of any upload of its quant.
    repo: str | None = None
    # A split file (-00001-of-00002) whose other parts are not published
    # under its name: they ship elsewhere in the repository, as a model's
    # lookup table in an "ngram/" folder does.
    parts_missing: bool = False
    # Sizes of the parts of a complete split file, in order. A file that
    # carries a model's lookup table often has it as a part of its own (the
    # last for Unsloth, the second for orcarouter's Q8_0).
    part_bytes: tuple[int, ...] = ()


@dataclass(frozen=True)
class LookupFile:
    """A file that holds a model's lookup table and nothing else.

    llama.cpp reads it next to a file that leaves the table out, given with
    ``--ple``.
    """

    filename: str
    file_size_bytes: int | None = None


@dataclass
class ModelInfo:
    id: str  # HF repo ID
    family_id: str  # grouping key
    name: str
    parameter_count: int  # total parameters
    parameter_count_active: int | None = None  # MoE active params
    architecture: str = ""  # "llama", "qwen2", "mixtral" etc
    is_moe: bool = False
    context_length: int | None = None
    license: str | None = None
    published_at: str | None = None
    downloads: int = 0
    likes: int = 0
    gguf_variants: list[GGUFVariant] = field(default_factory=list)
    benchmark_scores: dict[str, float] = field(default_factory=dict)
    base_model: str | None = None  # cardData.base_model
    base_model_relation: str | None = None  # e.g. quantized, finetune, merge
    tags: tuple[str, ...] = ()  # Hugging Face provenance and capability tags
    # Sliding-window-attention KV-cache modeling. Only populated for
    # architectures whose mainline runtimes actually honor interleaved SWA
    # (Gemma-2/3, gpt-oss, Cohere2); left None otherwise so VRAM estimates
    # stay conservative. sliding_window is the local-attention window in
    # tokens; sliding_window_global_ratio is the fraction of layers that use
    # full (global) attention (0.0 = pure SWA, 1.0 = fully dense).
    sliding_window: int | None = None
    sliding_window_global_ratio: float | None = None
    # Layer and attention shape from the repository's config.json, when it
    # has been fetched. None means only the parameter-count heuristics apply.
    shape: ModelShape | None = None
    # Hub commit of the repository when it was listed. The index keeps it for
    # repositories with real file sizes, reused while it holds.
    sha: str | None = None
    # Real size of a pre-quantized checkpoint's weights, from the index.
    weight_bytes: int | None = None
    # Files of the repository that hold the lookup table alone, for a model
    # whose GGUFs leave it out (agentionai's "-PLE" file, an "engram/" or
    # "ngram/" folder, a table ".gguf_file").
    lookup_files: tuple[LookupFile, ...] = ()


@dataclass
class ModelFamily:
    family_id: str
    display_name: str
    base_model: ModelInfo
    variants: list[ModelInfo] = field(default_factory=list)
    best_benchmark: dict[str, float] = field(default_factory=dict)
