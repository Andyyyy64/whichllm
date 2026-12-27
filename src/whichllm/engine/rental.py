"""Choose which rented GPUs to show for one model (``whichllm plan --rent``)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from whichllm.constants import (
    DEFAULT_BYTES_PER_WEIGHT,
    GPU_BANDWIDTH,
    QUANT_BYTES_PER_WEIGHT,
    _GiB,
)
from whichllm.engine.performance import estimate_tok_per_sec
from whichllm.engine.vram import estimate_vram
from whichllm.hardware.gpu_simulator import create_synthetic_gpu
from whichllm.hardware.rental_prices import RentalPrice
from whichllm.models.types import GGUFVariant, ModelInfo

# A dearer GPU is listed only when it is this much faster than the last one, and
# it replaces the last one when it costs hardly more.
_WORTHWHILE_SPEEDUP = 1.1
_SAME_PRICE = 1.1
MAX_OPTIONS = 5


@dataclass(frozen=True)
class RentalOption:
    price: RentalPrice
    estimated_tok_per_sec: float


def rental_options(
    model: ModelInfo,
    context_length: int,
    target_quant: str,
    prices: Iterable[RentalPrice],
) -> list[RentalOption]:
    """Rented GPUs that hold the whole model, cheapest first.

    Each GPU after the first costs more and is faster than the one before it.
    A GPU that costs more without being faster is left out, and so is one that
    a faster GPU matches in price.
    """
    bpw = QUANT_BYTES_PER_WEIGHT.get(target_quant.upper(), DEFAULT_BYTES_PER_WEIGHT)
    variant = GGUFVariant(
        filename="",
        quant_type=target_quant,
        file_size_bytes=int(model.parameter_count * bpw),
    )
    required = estimate_vram(model, variant, context_length)

    options: list[RentalOption] = []
    for price in sorted(prices, key=lambda p: (p.usd_per_hour, -p.vram_gb, p.gpu)):
        if price.vram_gb * _GiB < required:
            continue
        gpu = create_synthetic_gpu(price.gpu, price.vram_gb)
        # Same figure as the compatibility table where that table has one.
        bandwidth = GPU_BANDWIDTH.get(price.gpu) or gpu.memory_bandwidth_gbps
        if not bandwidth:
            continue
        gpu = replace(gpu, memory_bandwidth_gbps=bandwidth)
        speed = estimate_tok_per_sec(model, variant, gpu, "full_gpu")
        if options:
            last = options[-1]
            if speed < last.estimated_tok_per_sec * _WORTHWHILE_SPEEDUP:
                continue
            if price.usd_per_hour <= last.price.usd_per_hour * _SAME_PRICE:
                options.pop()
        options.append(RentalOption(price=price, estimated_tok_per_sec=speed))
    return options[:MAX_OPTIONS]
