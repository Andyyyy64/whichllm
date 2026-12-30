"""Lookup tables that runtimes read a row at a time instead of keeping resident.

Some models carry very large embedding tables that each token reads only a
few rows of: Qwen3.8-Flash-Next's per-layer n-gram table (51.2B parameters),
Qwen4's (20.5B) and DeepSeek V4.1's Engram tables (196.6B). llama.cpp keeps
such a tensor memory-mapped on disk and reads the rows it needs
(``--lazy-mode``, on by default for tensors over 4 GiB), so the table needs
disk space but neither VRAM nor RAM, and adds nothing to what a token reads
from memory.

Uploads ship the table three ways: inside the model's file, as the last part
of a split file, or as a file of its own, in the same repository or another,
that llama.cpp is given with ``--ple`` next to a file that leaves the table
out.
"""

from __future__ import annotations

from whichllm.constants import QUANT_BYTES_PER_WEIGHT
from whichllm.models.gguf import NO_LOOKUP_TABLE_RE, quant_table_key
from whichllm.models.types import GGUFVariant, LookupFile, ModelInfo

# llama.cpp's --lazy-mode auto leaves tensors over 4 GiB on disk.
_LAZY_MIN_BYTES = 4 * 1024**3
# GGUF uploads keep these tables at IQ4_NL or better (ISTA-DASLab's packs hold
# the n-gram table at 4.5 bits whatever the rest of the file uses).
MIN_TABLE_BYTES_PER_PARAM = 4.5 / 8
# The rest of a checkpoint is never this small next to its table, so a file
# the table would fill past this share does not hold it: the table ships as a
# file of its own, or the file is the table alone.
_MAX_FILE_SHARE = 0.9
# Bits per parameter of the formats a table part comes in: IQ4_XS, IQ4_NL or
# Q4_0, Q5_0, Q5_1, Q6_K, Q8_0 and BF16. A part that is the table alone is the
# table's tensor at one of them plus a small GGUF header: the table parts of
# Unsloth, ISTA-DASLab, AtomicChat, orcarouter and janghaneul come within
# 12 MB of it, while parts of weights land 54 MB or more away.
_TABLE_PART_BITS = (4.25, 4.5, 5.5, 6.0, 6.5625, 8.5, 16.0)
_TABLE_PART_SLACK = 16 * 1024**2
_TABLE_PART_SHARE = 0.0002
# How far a parameter count may sit from the size in a name, or from that
# size plus the table, and still read as one of the two (Qwen4's 35B is
# 35.9B with its MTP head).
_NAME_SIZE_SLACK = 0.08
# Routed experts make up at least this share of a lookup model without its
# table (Qwen4 90%, Flash-Next 96%, DeepSeek V4.1 97%).
_MIN_ROUTED_SHARE_OF_MODEL = 0.85
# A pruned upload keeps at least this share of the routed experts (REAP 25%
# and 50%, FangZhangTNS's 192 and 256 of 512).
_MIN_PRUNED_SHARE = 0.3


def lookup_params(model: ModelInfo) -> int:
    """Parameters in the model's lookup tables, 0 when it has none."""
    shape = model.shape
    params = shape.lookup_params if shape else 0
    if params <= 0 or params >= model.parameter_count:
        return 0
    return params


def counts_lookup_table(model: ModelInfo) -> bool:
    """True when ``model.parameter_count`` includes its lookup table.

    Uploads disagree. GGUF metadata counts the table (bartowski's Qwen4 at
    56.4B), while a size taken from the name leaves it out the way Qwen counts
    the model (Qwen4-35B-A3B at 35B, next to a 20.5B table), and so does
    agentionai's Gyro (125.7B of Flash-Next's 176.9B). A size in the name
    settles it: the count sits near that size, or near the size plus the
    table. A name can count the table as well (POCKET-Darwin-180B is all of
    Flash-Next's 176.9B), and then what is left without the table is just the
    model around its routed experts. Without a size, a count just above the
    routed experts the shape declares is the whole model without its table
    (routed experts are 90 to 97% of Qwen4, Flash-Next and DeepSeek V4.1
    without it). Any other count
    includes the table unless taking it out leaves less than a pruned model
    keeps of the experts: FangZhangTNS's 256-of-512-expert Flash-Next counts
    116.5B with the table, Gyro-Coder 65.3B without it.
    """
    params = lookup_params(model)
    count = model.parameter_count
    if not params:
        return True
    from whichllm.engine.moe import routed_expert_params
    from whichllm.models.parameters import _extract_size_hint_from_id

    routed = routed_expert_params(model)
    if routed and routed <= count - params <= routed / _MIN_ROUTED_SHARE_OF_MODEL:
        return True
    size = _extract_size_hint_from_id(model.id)
    if size:
        if abs(count - (size + params)) <= (size + params) * _NAME_SIZE_SLACK:
            return True
        if abs(count - size) <= size * _NAME_SIZE_SLACK:
            return False
    if routed is None:
        return True
    if routed <= count <= routed / _MIN_ROUTED_SHARE_OF_MODEL:
        return False
    return count - params >= routed * _MIN_PRUNED_SHARE


def table_free_params(model: ModelInfo) -> int:
    """The model's parameters outside its lookup table."""
    if counts_lookup_table(model):
        return model.parameter_count - lookup_params(model)
    return model.parameter_count


def lazy_lookup_params(model: ModelInfo) -> int:
    """Lookup parameters a runtime leaves on disk, 0 when it keeps them."""
    params = lookup_params(model)
    if params * MIN_TABLE_BYTES_PER_PARAM < _LAZY_MIN_BYTES:
        return 0
    return params


def _is_table_size(params: int, size: int | None) -> bool:
    """True when ``size`` is the table's alone in one of its formats."""
    if not size:
        return False
    for bits in _TABLE_PART_BITS:
        expected = params * bits / 8
        if abs(size - expected) <= _TABLE_PART_SLACK + expected * _TABLE_PART_SHARE:
            return True
    return False


def _table_part(params: int, variant: GGUFVariant) -> int:
    """Size of the part of a split file that is the table alone, else 0.

    Part 1 holds the file's metadata and is never the table.
    """
    for size in variant.part_bytes[1:]:
        if _is_table_size(params, size):
            return size
    return 0


def _marks_table_free_builds(model: ModelInfo) -> bool:
    """True when the repository names its builds without the table "noPLE"."""
    return any(NO_LOOKUP_TABLE_RE.search(v.filename) for v in model.gguf_variants)


def metadata_counts_table(model: ModelInfo) -> bool | None:
    """Whether the repository's own metadata counts the lookup table.

    The Hub totals the tensors of the GGUF, so its count tells whether the
    file holds the table. None when the count was only read from the name.
    """
    from whichllm.models.parameters import _extract_size_hint_from_id

    if model.parameter_count == _extract_size_hint_from_id(model.id):
        return None
    return counts_lookup_table(model)


def _size_has_table(model: ModelInfo, variant: GGUFVariant) -> bool | None:
    """Whether ``variant`` is too large for its quant without the table.

    Xylolabs' IQ1_M is 22.9 GB where 35B at IQ1_M is 10.2 GB, and the table
    adds 11.5 GB at least. A guessed size tells whether the guess counted the
    table, not whether the file holds it. None for an unknown quant.
    """
    key = quant_table_key(variant.quant_type, QUANT_BYTES_PER_WEIGHT)
    per_weight = QUANT_BYTES_PER_WEIGHT.get(key)
    if per_weight is None:
        return None
    without = table_free_params(model) * per_weight
    smallest_table = lazy_lookup_params(model) * MIN_TABLE_BYTES_PER_PARAM
    return variant.file_size_bytes > without + smallest_table / 2


def lazy_lookup_bytes(
    model: ModelInfo, file_bytes: int, variant: GGUFVariant | None = None
) -> int:
    """Bytes of ``file_bytes`` that are lookup tables left on disk.

    A file named as one without the table, a split file whose other parts
    ship elsewhere, and one the table would nearly fill hold none of it and
    stay resident whole. A split file with a part of the table's size holds
    the table there. Otherwise the parameter count in the metadata tells, then
    the file's size for its quant, and failing both a repository that ships
    the table on its own is taken to leave it out of the model.
    """
    params = lazy_lookup_params(model)
    if not params or file_bytes <= 0:
        return 0
    if variant is not None:
        if NO_LOOKUP_TABLE_RE.search(variant.filename) or variant.parts_missing:
            return 0
        table = _table_part(params, variant)
        if table:
            return min(table, file_bytes)
        # The count describes one file of the repository, so it says nothing
        # about the others where builds without the table are marked "noPLE"
        # next to whole ones, as in agentionai's.
        if not _marks_table_free_builds(model):
            counted = metadata_counts_table(model)
            # Yanyun233 keeps the table in another repository: 35.04B
            # parameters and a 19.6 GB Q4_K_M that read 8.0 GB.
            if counted is False:
                return 0
            # anik-jha's 13.4 GB REAP50 file next to its ".gguf_file" table
            # has only the name's 35B to go by. AtomicChat's 55.5B counts the
            # table, so a table file next to it is a spare.
            if counted is None:
                held = _size_has_table(model, variant)
                if held is None:
                    held = not model.lookup_files
                if not held:
                    return 0
    total = table_free_params(model) + params
    per_param = max(file_bytes / total, MIN_TABLE_BYTES_PER_PARAM)
    table = int(params * per_param)
    if table > file_bytes * _MAX_FILE_SHARE:
        return 0
    return table


def separate_lookup_file(
    model: ModelInfo, variant: GGUFVariant | None
) -> LookupFile | None:
    """The table file llama.cpp needs with ``--ple`` next to ``variant``.

    None when the variant's own files hold the table, or when the repository
    has no file of the table alone (``leaves_lookup_out`` tells those apart).
    The smallest table file at 4.25 bits or more is the one named: those
    formats differ little next to the error of the weights around them, and
    barozp's 2-bit copy would cost more.
    """
    if not model.lookup_files or not leaves_lookup_out(model, variant):
        return None
    floor = lazy_lookup_params(model) * min(_TABLE_PART_BITS) / 8 - _TABLE_PART_SLACK

    def preference(table: LookupFile) -> tuple[bool, float]:
        size = table.file_size_bytes
        if not size:
            return (True, float("inf"))
        return (size < floor, size)

    return min(model.lookup_files, key=preference)


def leaves_lookup_out(model: ModelInfo, variant: GGUFVariant | None) -> bool:
    """True when ``variant``'s files leave out a table the model needs."""
    if variant is None or not lazy_lookup_params(model):
        return False
    if NO_LOOKUP_TABLE_RE.search(variant.filename) or variant.parts_missing:
        return True
    counted = metadata_counts_table(model)
    if counted is None and not model.lookup_files:
        return not variant.is_estimated and _size_has_table(model, variant) is False
    if counted and not model.lookup_files:
        return False
    return lazy_lookup_bytes(model, variant.file_size_bytes, variant) == 0


def resident_params(model: ModelInfo) -> int:
    """Parameters a runtime keeps in VRAM or RAM."""
    if not lazy_lookup_params(model):
        return model.parameter_count
    return table_free_params(model)


__all__ = [
    "counts_lookup_table",
    "lazy_lookup_bytes",
    "lazy_lookup_params",
    "leaves_lookup_out",
    "lookup_params",
    "resident_params",
    "separate_lookup_file",
    "table_free_params",
]
