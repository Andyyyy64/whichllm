"""Hourly rent of cloud GPUs, read only for ``whichllm plan --rent``.

FastGPU publishes the lowest current rate per GPU model without a key. The
request asks for the whole list, so it never says which model is planned or
what hardware this machine has.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from whichllm.utils import _current_version

SOURCE_NAME = "fastgpu.co"
SOURCE_URL = "https://fastgpu.co"
PRICES_URL = f"{SOURCE_URL}/api/v1/gpus"
# Tells the site that a visitor came from this table, and nothing else.
_REFERRER = "?utm_source=whichllm"
_TIMEOUT_SECONDS = 10.0
_SLUG_RE = re.compile(r"[a-z0-9][a-z0-9-]*")


class RentalPricesError(Exception):
    """The price list could not be read."""


@dataclass(frozen=True)
class RentalPrice:
    """The lowest hourly rate for one whole GPU."""

    gpu: str
    vram_gb: float
    usd_per_hour: float
    cloud: str
    url: str


@dataclass(frozen=True)
class RentalPriceList:
    prices: list[RentalPrice]
    # When the source last read the clouds' prices (ISO 8601), if it says so.
    updated_at: str | None = None


def _parse_row(row: dict) -> RentalPrice | None:
    # Part of a card has part of its memory: use the lowest whole card then.
    if row.get("cheapest_shared_gpu"):
        whole = row.get("cheapest_whole_gpu") or {}
        usd, cloud = whole.get("usd_hr"), whole.get("provider")
    else:
        usd, cloud = row.get("cheapest_usd_hr"), row.get("cheapest_provider")

    gpu, slug, vram_gb = row.get("gpu"), row.get("slug"), row.get("vram_gb")
    if not all(isinstance(text, str) and text for text in (gpu, slug, cloud)):
        return None
    if not all(isinstance(n, (int, float)) and n > 0 for n in (usd, vram_gb)):
        return None
    if not _SLUG_RE.fullmatch(slug):
        return None
    return RentalPrice(
        gpu=gpu,
        vram_gb=float(vram_gb),
        usd_per_hour=float(usd),
        cloud=cloud,
        url=f"{SOURCE_URL}/gpus/{slug}{_REFERRER}",
    )


def fetch_rental_prices() -> RentalPriceList:
    """Read the current rates of single GPUs. Raises RentalPricesError."""
    try:
        response = httpx.get(
            PRICES_URL,
            params={"single_gpu": "true"},
            headers={"User-Agent": f"whichllm/{_current_version()}"},
            timeout=_TIMEOUT_SECONDS,
            follow_redirects=True,
        )
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError as e:
        raise RentalPricesError(f"HTTP {e.response.status_code}") from e
    except httpx.HTTPError as e:
        raise RentalPricesError(str(e) or type(e).__name__) from e
    except ValueError as e:
        raise RentalPricesError("the answer was not JSON") from e

    rows = payload.get("gpus") if isinstance(payload, dict) else None
    parsed = [_parse_row(row) for row in rows or [] if isinstance(row, dict)]
    prices = [price for price in parsed if price is not None]
    if not prices:
        raise RentalPricesError("the answer held no prices")
    updated_at = payload.get("updated_at")
    return RentalPriceList(
        prices=prices,
        updated_at=updated_at if isinstance(updated_at, str) else None,
    )
