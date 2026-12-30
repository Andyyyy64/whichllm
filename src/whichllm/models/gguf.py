"""GGUF filename parsing and variant extraction helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping

from whichllm.constants import DEFAULT_BYTES_PER_WEIGHT, QUANT_BYTES_PER_WEIGHT
from whichllm.models.types import GGUFVariant, LookupFile

_GGUF_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
# Files published next to the weights that are not the model: vision
# projectors and speculative-decoding drafts (DFlash, DSpark).
# DeepSeek V4.1's Engram table ships as its own GGUF next to the model, and
# so does Qwen3.8-Flash-Next's n-gram table (agentionai's "-PLE-" file, or
# a split part in an "ngram/" folder). A "-noPLE" build is the model.
# llama.cpp looks for an MTP head under "mtp-<model>.gguf"; "MTP" later in the
# name marks a whole model that has one. aidevgen spells it "mtphead-<model>".
_AUXILIARY_GGUF_RE = re.compile(
    r"mmproj|(?:^|/)mtp(?:[-_]?head)?-"
    r"|(?:^|[-_./])(?:dflash\d*|dspark|draft|engram|ngram|ple)(?:[-_./]|$)",
    re.IGNORECASE,
)
# A file named as one without the lookup table (agentionai's "-noPLE" builds,
# run with --ple and a table file of their own).
NO_LOOKUP_TABLE_RE = re.compile(
    r"(?:^|[-_./])no(?:ple|ngram|engram)(?:[-_./]|$)", re.IGNORECASE
)
# No quant of a whole model is this small (IQ1_S is about 1.6 bits per
# weight), so a real file below it holds something else.
_MIN_BITS_PER_WEIGHT = 1.0
# Mixed-precision files run small for their label (unsloth's gpt-oss F16 holds
# 0.28x of it), but a file under this share is a LoRA or a head, whatever it is
# called: "MTP" alone marks whole models far more often than heads.
_MIN_SHARE_OF_QUANT = 0.2

# Filename quant tokens that name the same format under a different spelling
# than the canonical key used by QUANT_BYTES_PER_WEIGHT / QUANT_QUALITY_PENALTY.
_QUANT_ALIASES = {
    "FP16": "F16",
    "FP32": "F32",
}


def quant_table_key(quant_type: str, table: Mapping[str, float]) -> str:
    """The key a quant label rates under in ``table``.

    Uploaders add suffixes to a format (Q6_K_L, UD-Q4_K_XL, IQ1_M_XL,
    IQ4_XS_FLAT). Rated as an unknown label, a 1-bit file would lose as little
    quality as a 4-bit one, so the suffixes come off until the format matches.
    """
    label = quant_type.upper()
    key = label
    while key not in table and "_" in key:
        key = key.rsplit("_", 1)[0]
    return key if key in table else label


def _extract_quant_type(filename: str) -> str:
    """Extract quantization type from a GGUF filename.

    The label keeps what recipes need: the Hub resolves ``repo:Q4_K_XL`` but
    answers 400 to ``repo:Q4_K``, so a suffix stays on the label and tables
    read it through ``quant_table_key``. Returns "unknown" when nothing matches.
    """
    patterns = [
        r"[.-](Q\d+_K_(?:XL|[SMLAP])(?![A-Z0-9]))",
        r"[.-](Q\d+_\d+)",
        r"[.-](Q\d+_K)",
        r"[.-](TQ\d+_\d+)",
        r"[.-](IQ\d+_\w+)",
        r"[.-](MXFP4|NVFP4)",
        r"[.-](F16|FP16|BF16|F32|FP32)",
    ]
    upper = filename.upper()
    for pattern in patterns:
        m = re.search(pattern, upper)
        if m:
            quant = m.group(1)
            return _QUANT_ALIASES.get(quant, quant)
    return "unknown"


def _estimate_gguf_size(param_count: int, quant_type: str) -> int:
    """Estimate GGUF file size from parameter count and quantization type."""
    key = quant_table_key(quant_type, QUANT_BYTES_PER_WEIGHT)
    return int(param_count * QUANT_BYTES_PER_WEIGHT.get(key, DEFAULT_BYTES_PER_WEIGHT))


def _split_part(filename: str) -> int:
    """0 for a single file, else the part number of a split GGUF."""
    match = _GGUF_SPLIT_RE.search(filename)
    return int(match.group(1)) if match else 0


def holds_the_whole_model(size_bytes: int, quant: str, param_count: int) -> bool:
    """False for a file too small to be the model at the quant on its label."""
    if size_bytes <= 0 or param_count <= 0:
        return True
    if size_bytes * 8 / param_count < _MIN_BITS_PER_WEIGHT:
        return False
    key = quant_table_key(quant, QUANT_BYTES_PER_WEIGHT)
    expected = param_count * QUANT_BYTES_PER_WEIGHT.get(key, DEFAULT_BYTES_PER_WEIGHT)
    return size_bytes >= expected * _MIN_SHARE_OF_QUANT


def holds_no_whole_model(data: dict, param_count: int) -> bool:
    """True when every GGUF's size is known and none could hold the model."""
    sizes: dict[str, int] = {}
    for sib in data.get("siblings") or []:
        name = sib.get("rfilename", "")
        if not name.endswith(".gguf"):
            continue
        size = _sibling_size(sib)
        if size is None:
            return False
        stem = _GGUF_SPLIT_RE.sub("", name)
        sizes[stem] = sizes.get(stem, 0) + size
    return bool(sizes) and (
        max(sizes.values()) * 8 < param_count * _MIN_BITS_PER_WEIGHT
    )


def _extract_gguf_variants(data: dict, param_count: int) -> list[GGUFVariant]:
    """Extract GGUF variants from HF sibling metadata.

    One variant per quant: a single file, or the parts of one split file
    (-00001-of-00003) summed. Other files with the same quant are separate
    downloads (an MTP build next to the plain one, Q4_0's ARM repacks), so
    they do not add to its size. Vision projectors (mmproj) and draft
    models are not the model's weights, and neither is a file too small to
    hold it.
    """
    # quant -> file stem (split suffix removed) -> its parts
    files: dict[str, dict[str, _Download]] = {}
    siblings = data.get("siblings", []) or []
    for sib in siblings:
        fname = sib.get("rfilename", "")
        if not fname.endswith(".gguf") or fname.startswith("."):
            continue
        if _AUXILIARY_GGUF_RE.search(fname):
            continue
        quant = _extract_quant_type(fname)
        if quant == "unknown":
            continue
        download = files.setdefault(quant, {}).setdefault(
            _GGUF_SPLIT_RE.sub("", fname), _Download(fname)
        )
        download.add(fname, _sibling_size(sib))

    gguf_variants = []
    for quant, stems in files.items():
        candidates = [
            download
            for download in stems.values()
            # A draft, LoRA or MTP head published next to the weights.
            if download.size_missing
            or holds_the_whole_model(download.size, quant, param_count)
        ]
        if not candidates:
            continue
        # A single file before a split one, else the first listed.
        download = min(candidates, key=lambda d: _split_part(d.filename) > 0)
        is_estimated = download.size_missing or download.size <= 0
        gguf_variants.append(
            GGUFVariant(
                filename=download.filename,
                quant_type=quant,
                file_size_bytes=(
                    _estimate_gguf_size(param_count, quant)
                    if is_estimated
                    else download.size
                ),
                is_estimated=is_estimated,
                parts_missing=download.parts_missing,
                part_bytes=download.part_bytes,
            )
        )
    return gguf_variants


def _sibling_size(sib: dict) -> int | None:
    size = sib.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        return None
    return size


class _Download:
    """One file, or the parts of one split file, as the repository lists it."""

    def __init__(self, filename: str) -> None:
        # The file to download: part 1 of a split file.
        self.filename = filename
        self.total = _split_total(filename)
        self.parts: dict[int, int | None] = {}

    def add(self, filename: str, size: int | None) -> None:
        self.parts[_split_part(filename)] = size
        if _split_part(filename) < _split_part(self.filename):
            self.filename = filename

    @property
    def size(self) -> int:
        return sum(size for size in self.parts.values() if size)

    @property
    def size_missing(self) -> bool:
        return any(size is None for size in self.parts.values())

    @property
    def parts_missing(self) -> bool:
        return self.total > 1 and len(self.parts) < self.total

    @property
    def part_bytes(self) -> tuple[int, ...]:
        """The sizes of a complete split file's parts, when all are known."""
        if self.total < 2 or self.parts_missing or self.size_missing:
            return ()
        return tuple(self.parts[n] or 0 for n in sorted(self.parts))


def _split_total(filename: str) -> int:
    """0 for a single file, else how many parts a split GGUF has."""
    match = _GGUF_SPLIT_RE.search(filename)
    return int(match.group(2)) if match else 0


# A file that holds a lookup table: an "engram" or "ngram" file or folder, or
# agentionai's "-PLE" file. Unsloth publishes spare copies of the table as
# ".gguf_file" so that "-hf repo:quant" does not take them for the model.
_LOOKUP_FILE_RE = re.compile(r"(?:^|[-_./])(?:engram|ngram|ple)(?:[-_./]|$)", re.I)
_LOOKUP_FILE_SUFFIXES = (".gguf", ".gguf_file")


def extract_lookup_files(data: dict) -> tuple[LookupFile, ...]:
    """Files of a repository that hold a lookup table and nothing else.

    Besides the files named as tables, the last part of a split file whose
    first part is missing counts: AmSach's Qwen4 builds share one
    "-00002-of-00002" table part between files published as part 1 only.
    """
    tables: list[LookupFile] = []
    parts: dict[str, dict[int, tuple[str, int | None]]] = {}
    for sib in data.get("siblings", []) or []:
        fname = sib.get("rfilename", "")
        if fname.startswith(".") or not fname.lower().endswith(_LOOKUP_FILE_SUFFIXES):
            continue
        if "mmproj" in fname.lower() or NO_LOOKUP_TABLE_RE.search(fname):
            continue
        size = _sibling_size(sib)
        if _LOOKUP_FILE_RE.search(fname):
            tables.append(LookupFile(fname, size))
        elif _split_total(fname) > 1:
            parts.setdefault(_GGUF_SPLIT_RE.sub("", fname), {})[_split_part(fname)] = (
                fname,
                size,
            )
    for stem_parts in parts.values():
        last = max(stem_parts)
        if 1 not in stem_parts and last == _split_total(stem_parts[last][0]):
            tables.append(LookupFile(*stem_parts[last]))
    return tuple(tables)
