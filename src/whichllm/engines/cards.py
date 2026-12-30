"""Engine cards: where each inference engine runs, what it reads and how it starts.

One JSON file per engine lives in ``data/engines``. Every value comes from the
engine's own repository or docs, listed under ``sources`` with the date it was
checked, so a card can be re-checked against its sources rather than trusted
from memory. A value the sources do not give stays out of the card.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from whichllm.data import DATA_DIR

ENGINE_DIR = DATA_DIR / "engines"

# "runner" reads any architecture its parser knows; "fixed_model" runs a short
# list of models from its own packs; "distributed" spans several machines.
KINDS = frozenset({"runner", "fixed_model", "distributed"})
# How much stands behind the card's speed: whichllm's own verified runs, public
# benchmarks with a source, or the engine's docs alone. Strongest first.
EVIDENCE = ("verified", "community", "documented")
STATUSES = frozenset({"active", "slowing", "dormant", "archived"})
# What the weekly upstream check compares: every release, or only the minor
# version, for an engine that ships patch releases several times a day.
TRACKS = frozenset({"release", "minor"})
OSES = frozenset({"linux", "windows", "darwin"})
ACCELS = frozenset({"cuda", "rocm", "metal", "sycl", "vulkan", "cpu"})
# "lazy_lookup": reads a model's lookup tables a row at a time from disk.
# "tensor_parallel": splits Hugging Face weights evenly over several GPUs.
# "paged_experts": keeps some of each MoE layer's experts on one GPU and pages
# the rest in from RAM.
MEMORY = frozenset(
    {
        "gpu",
        "layer_offload",
        "expert_offload",
        "cpu",
        "lazy_lookup",
        "tensor_parallel",
        "paged_experts",
    }
)
# Formats of Hugging Face weights (safetensors) an engine can read, named as
# whichllm.engine.quantization names them from the repository.
SAFETENSORS_FORMATS = frozenset(
    {"BF16", "FP16", "FP8", "INT8", "AWQ", "GPTQ", "NVFP4", "MXFP4", "BNB_4BIT"}
)

# Unknown keys are refused, so a typo cannot drop a value without a word.
_CARD_KEYS = frozenset(
    {
        "id", "name", "kind", "url", "evidence", "upstream", "checked_at",
        "sources", "platforms", "gguf", "memory", "serve", "port", "api",
        "install", "detect_binaries", "detect_paths", "probe", "version_args",
        "help_marker", "models", "wsl", "safetensors", "tensor_parallel",
        "format_min_compute_capability",
        "paged_experts", "note",
    }
)  # fmt: skip
_UPSTREAM_KEYS = frozenset({"github", "version", "released_at", "status", "track"})
_PLATFORM_KEYS = frozenset(
    {"os", "accel", "min_compute_capability", "requires_avx2", "note"}
)
_GGUF_KEYS = frozenset({"extra", "missing"})
_PROBE_KEYS = frozenset({"path", "contains"})
_PAGED_KEYS = frozenset({"flags", "formats", "format_flags", "shared_experts_flags"})
_MODEL_KEYS = frozenset({"id", "name", "base", "platforms", "packs", "note"})
_PACK_KEYS = frozenset(
    {
        "id", "name", "repo", "quant", "launch", "requires", "platforms",
        "docs_speed", "note",
    }
)  # fmt: skip
_DOCS_SPEED_KEYS = frozenset({"tok_per_sec", "hardware"})
_REQUIRES_KEYS = frozenset(
    {
        "disk_gb", "vram_gb", "ram_gb", "memory_gb", "mac_gb", "ssd", "nvme",
        "unified_memory",
    }
)  # fmt: skip
_SSD_KEYS = frozenset({"ram_gb", "vram_gb", "mac_gb"})

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CC_RE = re.compile(r"(\d+)\.(\d+)")
_GITHUB_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


class CardError(ValueError):
    """A card that does not follow the schema."""


@dataclass(frozen=True)
class Platform:
    """One way the engine runs: an OS set and an accelerator."""

    os: tuple[str, ...]
    accel: str
    min_compute_capability: tuple[int, int] | None = None
    requires_avx2: bool = False
    note: str | None = None


@dataclass(frozen=True)
class GgufSupport:
    """GGUF quant types beyond, or missing from, mainline llama.cpp."""

    extra: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class Requires:
    """What a pack needs, in GB as the engine's docs give them.

    The tiers are the GPU, RAM and the SSD. ``ram_gb`` or ``memory_gb`` (RAM
    and VRAM together) is what holds every expert in memory; ``ssd_ram_gb``
    and ``ssd_vram_gb`` are the least the engine runs with when it reads the
    experts that do not fit from the SSD.
    """

    disk_gb: float
    vram_gb: float | None = None  # the smallest GPU the pack runs on
    ram_gb: float | None = None
    memory_gb: float | None = None
    # The smallest Mac that keeps the pack in memory, by its whole memory. macOS
    # and Metal's limit on the GPU's share are allowed for, so on a Mac this
    # replaces ram_gb and memory_gb. ssd_mac_gb does the same for the SSD figures.
    mac_gb: float | None = None
    ssd_ram_gb: float | None = None
    ssd_vram_gb: float | None = None
    ssd_mac_gb: float | None = None
    nvme: bool = False  # the docs ask for an NVMe drive
    # Runs only where the GPU shares system RAM (a Mac, DGX Spark, Strix Halo),
    # so RAM and VRAM are one pool and a discrete GPU's RAM does not count.
    unified_memory: bool = False


@dataclass(frozen=True)
class DocsSpeed:
    """Decode speed the engine's docs measured for a pack, and on what."""

    tok_per_sec: float
    hardware: str


@dataclass(frozen=True)
class Pack:
    """One set of weights a fixed-model engine downloads for a model."""

    id: str  # the engine's own name for it
    name: str
    repo: str | None  # the Hugging Face repo with the files
    quant: str  # the GGUF quant type the experts use, for the quality estimate
    launch: str
    requires: Requires
    platforms: tuple[Platform, ...] = ()  # narrower than the model's, when set
    docs_speed: DocsSpeed | None = None
    note: str | None = None


@dataclass(frozen=True)
class FixedModel:
    """A model a fixed-model engine runs, and the packs it offers for it."""

    id: str
    name: str
    base: str  # the original model's repo, which the catalog scores
    packs: tuple[Pack, ...]
    platforms: tuple[Platform, ...] = ()  # narrower than the card's, when set
    note: str | None = None


@dataclass(frozen=True)
class PagedExperts:
    """How an engine keeps K of each MoE layer's experts on one GPU and pages
    the rest in from pinned RAM (SGLang's Paged Experts)."""

    # Takes {resident}, the experts per layer kept on the GPU, and may take
    # {fraction}, the static memory fraction K was worked out for.
    flags: str
    formats: tuple[str, ...]  # formats of Hugging Face weights it pages
    # (format, flags) a format needs on top, such as another MoE runner.
    format_flags: tuple[tuple[str, str], ...] = ()
    # Flags for a model with shared experts, which paging cannot fuse.
    shared_experts_flags: str | None = None


@dataclass(frozen=True)
class EngineCard:
    id: str
    name: str
    kind: str
    url: str
    evidence: str
    status: str
    version: str | None
    released_at: str | None
    github: str | None  # "owner/repo", when the source is on GitHub
    checked_at: str
    sources: tuple[str, ...]
    platforms: tuple[Platform, ...]
    gguf: GgufSupport | None
    memory: tuple[str, ...]
    serve: str | None
    port: int | None
    api: tuple[str, ...]
    install: tuple[tuple[str, str], ...]
    detect_binaries: tuple[str, ...]
    # (os or "all", path) pairs where an installer puts the engine.
    detect_paths: tuple[tuple[str, str], ...] = ()
    # GET this path on the default port; the reply must contain the text.
    probe_path: str | None = None
    probe_contains: str | None = None
    # Arguments that print the version, for binaries where that is safe.
    version_args: tuple[str, ...] = ()
    # Text only this engine's --help prints, for a binary name it shares.
    help_marker: str | None = None
    # The models a fixed_model engine runs; runners leave this empty.
    models: tuple[FixedModel, ...] = ()
    runs_in_wsl: bool = True  # False when the docs say it does not run under WSL
    # Formats of Hugging Face weights it serves (SAFETENSORS_FORMATS); empty
    # for an engine that reads only GGUF.
    safetensors: tuple[str, ...] = ()
    # (format, CUDA compute capability) for a format that needs a newer GPU
    # than the engine itself does.
    format_min_compute_capability: tuple[tuple[str, tuple[int, int]], ...] = ()
    # Flags that split the weights over {size} GPUs with tensor parallelism.
    tensor_parallel: str | None = None
    paged_experts: PagedExperts | None = None
    track: str = "release"  # see TRACKS
    note: str | None = None


def _fail(path: Path, message: str) -> CardError:
    return CardError(f"{path.name}: {message}")


def _known_keys(raw: dict, allowed: frozenset[str], where: str, path: Path) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise _fail(path, f"unknown key(s) in {where}: {', '.join(unknown)}")


def _text(data: dict, key: str, path: Path, *, optional: bool = False) -> str | None:
    value = data.get(key)
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _fail(path, f"{key!r} must be a non-empty string")
    return value


def _choice(data: dict, key: str, allowed, path: Path) -> str:
    value = _text(data, key, path)
    if value not in allowed:
        raise _fail(path, f"{key!r} is {value!r}, not one of {sorted(allowed)}")
    return value


def _strings(data: dict, key: str, path: Path) -> tuple[str, ...]:
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise _fail(path, f"{key!r} must be a list of strings")
    return tuple(value)


def _date(data: dict, key: str, path: Path, *, optional: bool = False) -> str | None:
    value = _text(data, key, path, optional=optional)
    if value is not None and not _DATE_RE.fullmatch(value):
        raise _fail(path, f"{key!r} must be YYYY-MM-DD, not {value!r}")
    return value


def _capability(value, path: Path) -> tuple[int, int]:
    match = _CC_RE.fullmatch(str(value))
    if match is None:
        raise _fail(path, "min_compute_capability is a CUDA 'major.minor'")
    return int(match.group(1)), int(match.group(2))


def _format_capabilities(
    raw, safetensors: tuple[str, ...], path: Path
) -> tuple[tuple[str, tuple[int, int]], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, dict) or not set(raw) <= set(safetensors):
        raise _fail(
            path,
            "'format_min_compute_capability' maps some of the card's safetensors "
            "to a CUDA 'major.minor'",
        )
    return tuple((name, _capability(raw[name], path)) for name in sorted(raw))


def _platform(raw: dict, path: Path) -> Platform:
    if not isinstance(raw, dict):
        raise _fail(path, "each platform must be an object")
    _known_keys(raw, _PLATFORM_KEYS, "a platform", path)
    oses = _strings(raw, "os", path)
    if not oses or not set(oses) <= OSES:
        raise _fail(path, f"platform os {oses} must be a subset of {sorted(OSES)}")
    accel = _choice(raw, "accel", ACCELS, path)
    capability = None
    if raw.get("min_compute_capability") is not None:
        if accel != "cuda":
            raise _fail(path, "min_compute_capability is a CUDA 'major.minor'")
        capability = _capability(raw["min_compute_capability"], path)
    return Platform(
        os=oses,
        accel=accel,
        min_compute_capability=capability,
        requires_avx2=bool(raw.get("requires_avx2", False)),
        note=_text(raw, "note", path, optional=True),
    )


def _gguf(raw, path: Path) -> GgufSupport | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _fail(path, "'gguf' must be an object")
    _known_keys(raw, _GGUF_KEYS, "'gguf'", path)
    return GgufSupport(
        extra=_strings(raw, "extra", path), missing=_strings(raw, "missing", path)
    )


def _detect_paths(raw, path: Path) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise _fail(path, "'detect_paths' maps an OS or 'all' to a list of paths")
    pairs = []
    for os_key, paths in raw.items():
        if os_key not in OSES | {"all"}:
            raise _fail(path, f"'detect_paths' key {os_key!r} is not an OS or 'all'")
        for entry in _strings(raw, os_key, path):
            pairs.append((os_key, entry))
    return tuple(pairs)


def _probe(raw, path: Path) -> tuple[str | None, str | None]:
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        raise _fail(path, "'probe' must be an object")
    _known_keys(raw, _PROBE_KEYS, "'probe'", path)
    probe_path = _text(raw, "path", path)
    if not probe_path.startswith("/"):
        raise _fail(path, "'probe' path starts with '/'")
    return probe_path, _text(raw, "contains", path)


def _paged_experts(
    raw, safetensors: tuple[str, ...], path: Path
) -> PagedExperts | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _fail(path, "'paged_experts' must be an object")
    _known_keys(raw, _PAGED_KEYS, "'paged_experts'", path)
    flags = _text(raw, "flags", path)
    if "{resident}" not in flags:
        raise _fail(path, "'paged_experts' flags take {resident}")
    formats = _strings(raw, "formats", path)
    if not formats or not set(formats) <= set(safetensors):
        raise _fail(path, "'paged_experts' formats are some of the card's safetensors")
    format_flags = raw.get("format_flags", {})
    if not isinstance(format_flags, dict) or not all(
        isinstance(value, str) and value for value in format_flags.values()
    ):
        raise _fail(path, "'paged_experts' format_flags maps a format to its flags")
    if not set(format_flags) <= set(formats):
        raise _fail(
            path, "'paged_experts' format_flags names a format it does not page"
        )
    return PagedExperts(
        flags=flags,
        formats=formats,
        format_flags=tuple(sorted(format_flags.items())),
        shared_experts_flags=_text(raw, "shared_experts_flags", path, optional=True),
    )


def _gb(raw: dict, key: str, path: Path, where: str) -> float | None:
    value = raw.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise _fail(path, f"{where} {key!r} must be a positive number of GB")
    return float(value)


def _requires(raw, path: Path, where: str) -> Requires:
    if not isinstance(raw, dict):
        raise _fail(path, f"{where} needs a 'requires' object")
    _known_keys(raw, _REQUIRES_KEYS, f"{where} 'requires'", path)
    ssd = raw.get("ssd") or {}
    if not isinstance(ssd, dict):
        raise _fail(path, f"{where} 'ssd' must be an object")
    _known_keys(ssd, _SSD_KEYS, f"{where} 'ssd'", path)
    disk = _gb(raw, "disk_gb", path, where)
    if disk is None:
        raise _fail(path, f"{where} needs 'disk_gb'")
    requires = Requires(
        disk_gb=disk,
        vram_gb=_gb(raw, "vram_gb", path, where),
        ram_gb=_gb(raw, "ram_gb", path, where),
        memory_gb=_gb(raw, "memory_gb", path, where),
        mac_gb=_gb(raw, "mac_gb", path, where),
        ssd_ram_gb=_gb(ssd, "ram_gb", path, where),
        ssd_vram_gb=_gb(ssd, "vram_gb", path, where),
        ssd_mac_gb=_gb(ssd, "mac_gb", path, where),
        nvme=bool(raw.get("nvme", False)),
        unified_memory=bool(raw.get("unified_memory", False)),
    )
    if (
        requires.ram_gb is None
        and requires.memory_gb is None
        and requires.ssd_ram_gb is None
    ):
        raise _fail(path, f"{where} says no memory it runs with")
    return requires


def _repo(raw: dict, key: str, path: Path, *, optional: bool = False) -> str | None:
    value = _text(raw, key, path, optional=optional)
    if value is not None and not _GITHUB_RE.fullmatch(value):
        raise _fail(path, f"{key!r} {value!r} is not owner/repo")
    return value


def _platforms(raw, path: Path, *, required: bool) -> tuple[Platform, ...]:
    if raw is None and not required:
        return ()
    if not isinstance(raw, list) or not raw:
        raise _fail(path, "'platforms' needs at least one entry")
    return tuple(_platform(p, path) for p in raw)


def _docs_speed(raw, path: Path, where: str) -> DocsSpeed | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _fail(path, f"{where} 'docs_speed' must be an object")
    _known_keys(raw, _DOCS_SPEED_KEYS, f"{where} 'docs_speed'", path)
    speed = raw.get("tok_per_sec")
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or speed <= 0:
        raise _fail(path, f"{where} 'docs_speed' needs a positive tok_per_sec")
    return DocsSpeed(float(speed), _text(raw, "hardware", path))


def _pack(raw, path: Path, model_id: str) -> Pack:
    if not isinstance(raw, dict):
        raise _fail(path, f"each pack of {model_id!r} must be an object")
    _known_keys(raw, _PACK_KEYS, f"a pack of {model_id!r}", path)
    pack_id = _text(raw, "id", path)
    return Pack(
        id=pack_id,
        name=_text(raw, "name", path),
        repo=_repo(raw, "repo", path, optional=True),
        quant=_text(raw, "quant", path).upper(),
        launch=_text(raw, "launch", path),
        requires=_requires(raw.get("requires"), path, f"pack {pack_id!r}"),
        platforms=_platforms(raw.get("platforms"), path, required=False),
        docs_speed=_docs_speed(raw.get("docs_speed"), path, f"pack {pack_id!r}"),
        note=_text(raw, "note", path, optional=True),
    )


def _models(raw, path: Path) -> tuple[FixedModel, ...]:
    if not isinstance(raw, list) or not raw:
        raise _fail(path, "a fixed_model card needs at least one model")
    models = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise _fail(path, "each model must be an object")
        _known_keys(entry, _MODEL_KEYS, "a model", path)
        model_id = _text(entry, "id", path)
        packs = entry.get("packs")
        if not isinstance(packs, list) or not packs:
            raise _fail(path, f"model {model_id!r} needs at least one pack")
        parsed = tuple(_pack(p, path, model_id) for p in packs)
        if len({p.id for p in parsed}) != len(parsed):
            raise _fail(path, f"model {model_id!r} repeats a pack id")
        models.append(
            FixedModel(
                id=model_id,
                name=_text(entry, "name", path),
                base=_repo(entry, "base", path),
                packs=parsed,
                platforms=_platforms(entry.get("platforms"), path, required=False),
                note=_text(entry, "note", path, optional=True),
            )
        )
    if len({m.id for m in models}) != len(models):
        raise _fail(path, "a model id appears twice")
    return tuple(models)


def parse_card(data: dict, path: Path) -> EngineCard:
    """Validate one card. Raises CardError naming the file and the field."""
    if not isinstance(data, dict):
        raise _fail(path, "a card is a JSON object")
    _known_keys(data, _CARD_KEYS, "the card", path)
    upstream = data.get("upstream")
    if not isinstance(upstream, dict):
        raise _fail(path, "'upstream' must be an object")
    _known_keys(upstream, _UPSTREAM_KEYS, "'upstream'", path)
    sources = _strings(data, "sources", path)
    if not sources or not all(s.startswith("https://") for s in sources):
        raise _fail(path, "'sources' needs at least one https URL")
    platforms = data.get("platforms")
    if not isinstance(platforms, list) or not platforms:
        raise _fail(path, "'platforms' needs at least one entry")
    memory = _strings(data, "memory", path)
    if not set(memory) <= MEMORY:
        raise _fail(path, f"'memory' {memory} must be a subset of {sorted(MEMORY)}")
    install = data.get("install", {})
    if not isinstance(install, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in install.items()
    ):
        raise _fail(path, "'install' maps a platform or 'docs' to a string")
    port = data.get("port")
    if port is not None and not (isinstance(port, int) and 0 < port < 65536):
        raise _fail(path, f"'port' {port!r} is not a TCP port")
    probe_path, probe_contains = _probe(data.get("probe"), path)
    github = _repo(upstream, "github", path, optional=True)
    kind = _choice(data, "kind", KINDS, path)
    if kind == "fixed_model":
        models = _models(data.get("models"), path)
    elif "models" in data:
        raise _fail(path, "only a fixed_model card lists 'models'")
    else:
        models = ()
    wsl = data.get("wsl", True)
    if not isinstance(wsl, bool):
        raise _fail(path, "'wsl' is true or false")
    if probe_path is not None and port is None:
        raise _fail(path, "'probe' needs the card's 'port'")
    safetensors = _strings(data, "safetensors", path)
    if not set(safetensors) <= SAFETENSORS_FORMATS:
        raise _fail(
            path,
            f"'safetensors' {safetensors} must be a subset of "
            f"{sorted(SAFETENSORS_FORMATS)}",
        )
    tensor_parallel = _text(data, "tensor_parallel", path, optional=True)
    if tensor_parallel is not None and "{size}" not in tensor_parallel:
        raise _fail(path, "'tensor_parallel' takes {size}, the number of GPUs")
    paged_experts = _paged_experts(data.get("paged_experts"), safetensors, path)
    for strategy, given in (
        ("tensor_parallel", tensor_parallel),
        ("paged_experts", paged_experts),
    ):
        if (strategy in memory) != (given is not None):
            raise _fail(
                path, f"'memory' lists {strategy} exactly when the card gives it"
            )
    card = EngineCard(
        id=_text(data, "id", path),
        name=_text(data, "name", path),
        kind=kind,
        url=_text(data, "url", path),
        evidence=_choice(data, "evidence", EVIDENCE, path),
        status=_choice(upstream, "status", STATUSES, path),
        version=_text(upstream, "version", path, optional=True),
        released_at=_date(upstream, "released_at", path, optional=True),
        github=github,
        checked_at=_date(data, "checked_at", path),
        sources=sources,
        platforms=_platforms(platforms, path, required=True),
        gguf=_gguf(data.get("gguf"), path),
        memory=memory,
        serve=_text(data, "serve", path, optional=True),
        port=port,
        api=_strings(data, "api", path),
        install=tuple(sorted(install.items())),
        detect_binaries=_strings(data, "detect_binaries", path),
        detect_paths=_detect_paths(data.get("detect_paths"), path),
        probe_path=probe_path,
        probe_contains=probe_contains,
        version_args=_strings(data, "version_args", path),
        help_marker=_text(data, "help_marker", path, optional=True),
        models=models,
        runs_in_wsl=wsl,
        safetensors=safetensors,
        format_min_compute_capability=_format_capabilities(
            data.get("format_min_compute_capability"), safetensors, path
        ),
        tensor_parallel=tensor_parallel,
        paged_experts=paged_experts,
        track=_choice(upstream, "track", TRACKS, path)
        if "track" in upstream
        else "release",
        note=_text(data, "note", path, optional=True),
    )
    if card.track == "minor" and card.version is None:
        raise _fail(path, "'track' minor needs the card's 'version'")
    if path.stem != card.id:
        raise _fail(path, f"the file is named after the id, {card.id!r}")
    return card


@lru_cache(maxsize=1)
def load_cards() -> tuple[EngineCard, ...]:
    """Every engine card, sorted by id."""
    cards = []
    for path in sorted(ENGINE_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise _fail(path, f"not valid JSON: {error}") from error
        cards.append(parse_card(data, path))
    return tuple(cards)


def card_by_id(engine_id: str) -> EngineCard | None:
    return next((card for card in load_cards() if card.id == engine_id), None)


def install_hint(card: EngineCard, os_name: str) -> str | None:
    """The install command for this OS, else the install docs."""
    commands = dict(card.install)
    if os_name in commands:
        return f"install with {commands[os_name]}"
    if "docs" in commands:
        return f"install from {commands['docs']}"
    return None


__all__ = [
    "ACCELS",
    "CardError",
    "DocsSpeed",
    "EVIDENCE",
    "EngineCard",
    "FixedModel",
    "GgufSupport",
    "Pack",
    "PagedExperts",
    "Platform",
    "Requires",
    "SAFETENSORS_FORMATS",
    "card_by_id",
    "install_hint",
    "load_cards",
    "parse_card",
]
