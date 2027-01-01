"""Resolve GPU memory bandwidth for *detected* hardware.

Detection passes the raw driver name (e.g. ``"NVIDIA GeForce RTX 5090 Laptop
GPU"``). Unlike ``--gpu`` simulation, where the user typed the name and a fuzzy
guess plus a ``(simulated)`` label is acceptable, a wrong match on real
hardware is worse than no data: giving a laptop card its desktop bandwidth
produces confidently wrong speed estimates and oversized recommendations
(issues #74, #61, #93).

So this resolver is deliberately strict:

* The hand-curated ``GPU_BANDWIDTH`` table stays authoritative and is tried
  first, so existing behaviour for known cards is unchanged.
* The curated lookup is mobile-aware: a laptop/Max-Q driver name will not match
  a desktop key (``"RTX 5090"`` no longer swallows ``"RTX 5090 Laptop GPU"``).
* dbgpu is only consulted to fill gaps, and only via an exact normalised-name
  hit or a name plus a VRAM-size suffix (``"RTX 4060 Ti 16 GB"``). It never
  falls back to fuzzy matching, so a variant qualifier (Ti / SUPER / Mobile /
  Max-Q / XT) can never be silently dropped onto the wrong card.
* ``"Laptop GPU"`` in a driver name (``"Laptop"`` in a name typed for
  ``--gpu``) is normalised to dbgpu's ``"Mobile"``.

The change is purely additive: cards already covered by ``GPU_BANDWIDTH`` keep
their exact value, and cards that previously resolved to ``None`` now get a
correct bandwidth whenever dbgpu can identify them safely.
"""

from __future__ import annotations

import functools
import logging
import re

from whichllm.constants import (
    GPU_BANDWIDTH,
    GPU_MEMORY_CLOCK_VARIANTS,
    GPU_VRAM_VARIANTS,
    _GiB,
)

logger = logging.getLogger(__name__)

_TRADEMARK_RE = re.compile(r"\((?:tm|r)\)", re.IGNORECASE)
_VENDOR_WORD_RE = re.compile(r"\b(?:nvidia|amd|ati|intel|corporation)\b", re.IGNORECASE)
_LAPTOP_GPU_RE = re.compile(r"\blaptop(?: gpu)?\b", re.IGNORECASE)
_TRAILING_GRAPHICS_RE = re.compile(r"\bgraphics\s*$", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_MOBILE_MARKER_RE = re.compile(r"\b(?:laptop|mobile|max-?q)\b", re.IGNORECASE)
_MOBILE_WORD_RE = re.compile(r"\bmobile\b", re.IGNORECASE)
# Driver names write VRAM bins without a space ("RTX A2000 12GB"); dbgpu
# writes "RTX A2000 12 GB" (#98).
_VRAM_NOSPACE_RE = re.compile(r"\b(\d+)GB\b", re.IGNORECASE)
# Data center drivers join the form factor and the memory with hyphens
# ("A800-SXM4-80GB") or put the memory first ("A800 80GB PCIe").
_FORM_FACTOR_HYPHEN_RE = re.compile(r"-(?=(?:pcie|sxm\d*|\d+\s?gb)\b)", re.IGNORECASE)
_ACTIVE_COOLING_RE = re.compile(r"(?<=GB) active\b", re.IGNORECASE)
_MEMORY_BEFORE_FORM_RE = re.compile(r"\b(\d+ GB) (Mobile|PCIe)$", re.IGNORECASE)
_WORKSTATION_EDITION_RE = re.compile(r"\s+workstation edition\b", re.IGNORECASE)
_NAMED_EDITION_RE = re.compile(r"\b(server|sff) edition\b", re.IGNORECASE)
_BRACKET_RE = re.compile(r"\[(.+)]")
# A dbgpu name may extend a matched query with a VRAM-size bin only
# ("RTX 4060 Ti 16 GB"). A variant word (Mobile, Ti, D, ...) is never benign.
_VRAM_SUFFIX_RE = re.compile(r"^\s+\d+\s*gb\b", re.IGNORECASE)
_VRAM_GB_RE = re.compile(r"(\d+)\s*gb", re.IGNORECASE)
_VARIANT_QUALIFIER_RE = re.compile(
    r"^\s+(?:ti|super|xt|xtx|gre|mobile|laptop|max-?q)\b",
    re.IGNORECASE,
)


def _compile_token_pattern(key: str) -> re.Pattern[str]:
    """Match ``key`` case-insensitively on alphanumeric token boundaries.

    Prevents short keys like ``"A100"``, ``"P100"``, ``"T4"``, or ``"M4"``
    from matching inside unrelated model names (``"RTX A1000"``,
    ``"Quadro P1000"``, ``"T400"``, ``"Tesla M40"``, ``"A800 SXM4"``,
    ``"RX 6800M"``).
    """
    return re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


def _normalize_detected_name(name: str) -> str:
    """Reduce a raw driver name toward dbgpu's naming convention."""
    text = _TRADEMARK_RE.sub("", name)
    text = _VENDOR_WORD_RE.sub("", text)
    text = _LAPTOP_GPU_RE.sub("Mobile", text)
    text = _TRAILING_GRAPHICS_RE.sub("", text)
    text = _WORKSTATION_EDITION_RE.sub("", text)
    text = _NAMED_EDITION_RE.sub(r"\1", text)
    text = _FORM_FACTOR_HYPHEN_RE.sub(" ", text)
    text = _VRAM_NOSPACE_RE.sub(r"\1 GB", text)
    text = _ACTIVE_COOLING_RE.sub(" PCIe", text)
    # Canonicalize the Mobile marker to a trailing position. dbgpu names the
    # workstation Ada laptops "RTX 2000 Mobile Ada Generation" (marker in the
    # middle) while drivers emit "RTX 2000 Ada Generation Laptop GPU" (marker
    # last). Moving it to the end on both sides makes the two orderings match.
    if _MOBILE_WORD_RE.search(text):
        text = f"{_MOBILE_WORD_RE.sub('', text)} Mobile"
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return _MEMORY_BEFORE_FORM_RE.sub(r"\2 \1", text)


_SORTED_BW_KEYS = sorted(GPU_BANDWIDTH, key=len, reverse=True)
_SORTED_BW_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    (key, _compile_token_pattern(key), GPU_BANDWIDTH[key]) for key in _SORTED_BW_KEYS
]
_SORTED_CLOCK_VARIANT_PATTERNS: list[
    tuple[str, re.Pattern[str], list[tuple[float, float]]]
] = [
    (key, _compile_token_pattern(key), GPU_MEMORY_CLOCK_VARIANTS[key])
    for key in sorted(GPU_MEMORY_CLOCK_VARIANTS, key=len, reverse=True)
]
_SORTED_VRAM_VARIANT_PATTERNS: list[tuple[str, re.Pattern[str], dict[int, float]]] = [
    (key, _compile_token_pattern(key), GPU_VRAM_VARIANTS[key])
    for key in sorted(GPU_VRAM_VARIANTS, key=len, reverse=True)
]


def _substring_bandwidth(name: str) -> float | None:
    """Curated ``GPU_BANDWIDTH`` lookup (longest key first), mobile-aware.

    Keys match on alphanumeric token boundaries so short keys do not swallow
    unrelated cards, and a desktop key never claims a laptop/Max-Q card.
    """
    if not name:
        return None
    name_is_mobile = bool(_MOBILE_MARKER_RE.search(name))
    for key, pattern, bandwidth in _SORTED_BW_PATTERNS:
        if pattern.search(name):
            if name_is_mobile and not _MOBILE_MARKER_RE.search(key):
                continue
            return bandwidth
    return None


def _static_bandwidth(name: str) -> float | None:
    """Curated lookup that also handles compound lspci names.

    Compound names like ``"Navi 22 [Radeon RX 6700/6700 XT/6750 XT /
    6800M/6850M XT]"`` list several variants; the first segment that resolves
    wins, with a ``"RX "`` prefix retry for bare segments like ``"6750 XT"``.
    dbgpu is never consulted for these: the name does not identify a single
    card, so the curated value for the listed family is the safest answer.
    """
    if not name:
        return None
    if "/" not in name:
        bandwidth = _substring_bandwidth(name)
        if bandwidth is not None:
            return bandwidth
        normalized = _normalize_detected_name(name)
        return _substring_bandwidth(normalized) if normalized != name else None
    bracket = _BRACKET_RE.search(name)
    raw = bracket.group(1) if bracket else name
    for seg in raw.split("/"):
        seg = seg.strip()
        if not seg:
            continue
        bandwidth = _substring_bandwidth(seg) or _substring_bandwidth(f"RX {seg}")
        if bandwidth is not None:
            return bandwidth
    return None


def _vram_gb(canonical_name: str) -> int | None:
    match = _VRAM_GB_RE.search(canonical_name)
    return int(match.group(1)) if match else None


@functools.lru_cache(maxsize=1)
def _dbgpu_index() -> tuple[object | None, dict[str, str] | None]:
    """Build ``{normalized_name: canonical_dbgpu_name}``.

    Returns ``(db, index)`` or ``(None, None)`` if dbgpu is unavailable, so the
    resolver degrades to static-only instead of raising.
    """
    try:
        from dbgpu import GPUDatabase

        db = GPUDatabase.default()
    except Exception as exc:  # pragma: no cover - dbgpu is a hard dependency
        logger.debug("dbgpu unavailable, using static bandwidth only: %s", exc)
        return None, None
    index: dict[str, str] = {}
    for canonical in db.names:
        index.setdefault(_normalize_detected_name(canonical).lower(), canonical)
    return db, index


def _dbgpu_names(query: str, index: dict[str, str]) -> list[str]:
    """The cards ``query`` names: one, or its VRAM bins when it gives none."""
    if query in index:
        return [index[query]]
    return [
        original
        for normalized, original in index.items()
        if normalized.startswith(query + " ")
        and _VRAM_SUFFIX_RE.match(normalized[len(query) :])
    ]


def _dbgpu_specs(name: str, vram_bytes: int | None) -> list[object]:
    """Strict dbgpu lookup. Never fuzzy-matches a variant away."""
    db, index = _dbgpu_index()
    if db is None or index is None:
        return []
    query = _normalize_detected_name(name).lower()
    if not query:
        return []

    # Drivers dropped the Tesla brand ("NVIDIA T4G") and leave out PCIe when a
    # card comes in no other form ("NVIDIA A40"); dbgpu spells out both. It also
    # calls the 6 GB RTX 3050 laptop part a refresh, which no driver does.
    for spelling in (
        query,
        f"tesla {query}",
        f"{query} pcie",
        query.replace(" mobile ", " refresh mobile "),
    ):
        candidates = _dbgpu_names(spelling, index)
        if candidates:
            break
    else:
        return []
    if vram_bytes and len(candidates) > 1:
        target_gb = round(vram_bytes / _GiB)
        same_vram = [c for c in candidates if _vram_gb(c) == target_gb]
        if same_vram:
            candidates = same_vram

    specs: list[object] = []
    for canonical in candidates:
        try:
            specs.append(db[canonical])
        except KeyError:  # pragma: no cover - canonical comes from the index
            continue
    return specs


def _dbgpu_bandwidth(name: str, vram_bytes: int | None) -> float | None:
    # If several VRAM bins remain (VRAM unknown or no bin matched it), take the
    # lowest bandwidth among them: an ambiguous match must never over-promise
    # speed. Bins of the same card usually share one value anyway.
    bandwidths = [
        float(bandwidth)
        for spec in _dbgpu_specs(name, vram_bytes)
        if (bandwidth := getattr(spec, "memory_bandwidth_gb_s", None))
    ]
    return min(bandwidths) if bandwidths else None


def dbgpu_compute_capability(
    name: str, vram_bytes: int | None = None
) -> tuple[int, int] | None:
    """CUDA compute capability of a detected NVIDIA card, or None if unknown."""
    capabilities = [
        (int(major), int(getattr(spec, "cuda_minor_version", None) or 0))
        for spec in _dbgpu_specs(name, vram_bytes)
        if (major := getattr(spec, "cuda_major_version", None))
    ]
    return min(capabilities) if capabilities else None


def _names_plain_card(name: str, key: str, pattern: re.Pattern[str]) -> bool:
    """Whether ``name`` is the ``key`` card itself, not its Ti or laptop sibling."""
    match = pattern.search(name)
    if not match:
        return False
    if _MOBILE_MARKER_RE.search(name) and not _MOBILE_MARKER_RE.search(key):
        return False
    return not _VARIANT_QUALIFIER_RE.match(name[match.end() :])


def _vram_variant_bandwidth(name: str, vram_bytes: int | None) -> float | None:
    """Disambiguate cards whose memory sizes differ in bus width.

    The driver calls both the 12 GB and the 8 GB card "RTX 3060", and only the
    memory size tells the 192-bit one from the 128-bit one. Returns ``None``
    for the size ``GPU_BANDWIDTH`` already describes and when VRAM is unknown.
    """
    if not name or not vram_bytes:
        return None
    vram_gb = round(vram_bytes / _GiB)
    for key, pattern, sizes in _SORTED_VRAM_VARIANT_PATTERNS:
        if vram_gb in sizes and _names_plain_card(name, key, pattern):
            return sizes[vram_gb]
    return None


def _memory_clock_variant_bandwidth(
    name: str, mem_clock_mhz: float | None
) -> float | None:
    """Disambiguate cards sold in multiple memory types by max memory clock.

    Some GPUs (e.g. GTX 1650 GDDR5 vs GDDR6) share a marketing name and PCI
    device id, so only the memory clock tells them apart. Returns the matching
    variant bandwidth when the name is a known dual-memory card and the clock is
    known, else ``None`` (so the caller falls back to the curated default).
    """
    if not name or not mem_clock_mhz or mem_clock_mhz <= 0:
        return None
    for key, pattern, thresholds in _SORTED_CLOCK_VARIANT_PATTERNS:
        if not _names_plain_card(name, key, pattern):
            continue
        for min_clock, bandwidth in thresholds:
            if mem_clock_mhz >= min_clock:
                return bandwidth
    return None


def resolve_detected_bandwidth(
    name: str,
    vram_bytes: int | None = None,
    mem_clock_mhz: float | None = None,
) -> float | None:
    """Best memory bandwidth (GB/s) for a detected GPU, or ``None`` if unknown.

    Memory-clock variant disambiguation wins first (for cards that share a name
    across memory types, e.g. GTX 1650 GDDR5/GDDR6); then the memory size, for
    cards that share a name across bus widths (RTX 3060 8 GB/12 GB); then curated
    ``GPU_BANDWIDTH``; then dbgpu fills the gaps. ``vram_bytes`` (when known)
    disambiguates same-name cards that ship in multiple VRAM bins;
    ``mem_clock_mhz`` (max memory clock, when known) disambiguates memory-type
    variants. With both unset, behaviour is identical to before.
    """
    if not name:
        return None
    variant = _memory_clock_variant_bandwidth(name, mem_clock_mhz)
    if variant is not None:
        return variant
    variant = _vram_variant_bandwidth(name, vram_bytes)
    if variant is not None:
        return variant
    return _static_bandwidth(name) or _dbgpu_bandwidth(name, vram_bytes)
