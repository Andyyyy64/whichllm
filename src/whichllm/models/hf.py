"""HuggingFace Hub client orchestration."""

from __future__ import annotations

import asyncio
import logging
import os
from urllib.parse import urlsplit
from dataclasses import dataclass, field

import httpx

from whichllm.models.http import (
    DEFAULT_ACCEPT_ENCODING,
    RETRYABLE_STATUS_CODES,
    get_with_retries,
)
from whichllm.models.parser import _extract_published_at, _parse_model
from whichllm.models.types import ModelInfo

logger = logging.getLogger(__name__)


@dataclass
class ModelFetchReport:
    """What a catalog fetch could not retrieve.

    ``failed`` lists requests that still failed after retries (rate limits,
    server errors, network errors). A catalog with failures is incomplete and
    should not be cached for the full TTL. ``unavailable`` lists curated repos
    that answered with a permanent client error, such as a renamed or gated
    repository; retrying soon would not change those.
    """

    failed: list[str] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.failed


_DEFAULT_HF_ENDPOINT = "https://huggingface.co"
# Concurrent per-model detail requests (publish-date backfill).
_DETAIL_CONCURRENCY = 8

_MODEL_EXPANDS = [
    "sha",
    "config",
    "safetensors",
    "gguf",
    "cardData",
    "tags",
    "siblings",
    "evalResults",
]

_MODEL_DETAIL_EXPANDS = [
    "sha",
    "config",
    "safetensors",
    "gguf",
    "cardData",
    "tags",
    "siblings",
    "evalResults",
    "downloads",
    "likes",
    "createdAt",
    "lastModified",
]

_FRONTIER_MODEL_IDS = (
    # Newest releases that lead 2026-Q2 benchmarks
    "moonshotai/Kimi-K2-Thinking",
    "moonshotai/Kimi-K2-Instruct",
    "moonshotai/Kimi-K2-Instruct-0905",
    "XiaomiMiMo/MiMo-V2.5-Pro",
    "XiaomiMiMo/MiMo-V2.5",
    "XiaomiMiMo/MiMo-V2-Flash",
    "deepseek-ai/DeepSeek-V4-Pro",
    "deepseek-ai/DeepSeek-V4-Flash",
    "deepseek-ai/DeepSeek-V3.2",
    "deepseek-ai/DeepSeek-V3.2-Exp",
    "deepseek-ai/DeepSeek-V3.1",
    "deepseek-ai/DeepSeek-R1-0528",
    "zai-org/GLM-5.1",
    "zai-org/GLM-5",
    "zai-org/GLM-5-FP8",
    "zai-org/GLM-5.1-FP8",
    "zai-org/GLM-4.7-Flash",
    "zai-org/GLM-4.6",
    "zai-org/GLM-4.5",
    "zai-org/GLM-4.5-Air",
    # Open-weight mid-size frontier
    "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen3.6-27B",
    "Qwen/Qwen3.6-35B-A3B",
    "Qwen/Qwen3.5-27B",
    "Qwen/Qwen3.5-35B-A3B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-Coder-Next",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "Qwen/Qwen3-235B-A22B",
    "Qwen/Qwen3-4B-Instruct-2507",
    # Large open-weight MoEs (planning / multi-GPU territory)
    "Qwen/Qwen3.5-122B-A10B",
    "Qwen/Qwen3-Coder-480B-A35B-Instruct",
    # Reasoning/thinking lines that do not auto-surface via cardinality
    "Qwen/QwQ-32B",
    "Qwen/Qwen3-4B-Thinking-2507",
    "deepseek-ai/DeepSeek-R1",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    # Other current open releases
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "google/gemma-3-27b-it",
    "google/gemma-3-12b-it",
    "google/gemma-4-31B-it",
    "google/gemma-4-26B-A4B-it",
    "meta-llama/Llama-3.3-70B-Instruct",
    "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "microsoft/phi-4",
    "microsoft/Phi-4-mini-instruct",
    "mistralai/Mistral-Large-Instruct-2411",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    "mistralai/Devstral-Small-2505",
    "mistralai/Codestral-22B-v0.1",
    "MiniMaxAI/MiniMax-M2",
    "MiniMaxAI/MiniMax-M2.5",
    # IBM Granite latest open releases
    "ibm-granite/granite-4.0-h-small",
    "ibm-granite/granite-4.0-h-tiny",
    "ibm-granite/granite-3.3-8b-instruct",
    "ibm-granite/granite-3.3-2b-instruct",
    # AllenAI Olmo-3
    "allenai/Olmo-3-7B-Instruct",
    "allenai/Olmo-3-1025-7B",
    # Nemotron 3 series
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
)


def _hf_endpoint() -> str:
    raw_endpoint = os.environ.get("HF_ENDPOINT")
    endpoint = _DEFAULT_HF_ENDPOINT if raw_endpoint is None else raw_endpoint.strip()
    if not endpoint:
        raise ValueError("HF_ENDPOINT must not be empty")
    if not endpoint.startswith(("http://", "https://")):
        raise ValueError("HF_ENDPOINT must start with http:// or https://")
    return endpoint.rstrip("/")


def _hf_api_url(path: str) -> str:
    return f"{_hf_endpoint()}/api/{path.lstrip('/')}"


# HF_TOKEN goes to Hugging Face itself. A mirror set in HF_ENDPOINT gets it
# only over https and only when WHICHLLM_HF_TOKEN_TO_ENDPOINT=1 says so.
_HF_TOKEN_HOSTS = ("huggingface.co", "hf.co")
_OPT_IN = {"1", "true", "yes", "on"}
_token_warning_shown = False


def _token_allowed(endpoint: str) -> bool:
    parsed = urlsplit(endpoint)
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    if host in _HF_TOKEN_HOSTS or host.endswith(".huggingface.co"):
        return True
    opt_in = os.environ.get("WHICHLLM_HF_TOKEN_TO_ENDPOINT", "").strip().lower()
    return opt_in in _OPT_IN


def _hf_headers() -> dict[str, str]:
    """Request headers for Hugging Face calls.

    HF_TOKEN (as used by huggingface_hub) raises rate limits and unlocks
    configs of gated repositories the token has accepted. It is sent to
    huggingface.co over https; a mirror in HF_ENDPOINT gets it only when
    WHICHLLM_HF_TOKEN_TO_ENDPOINT=1, and never over plain http.
    """
    global _token_warning_shown
    headers = {"Accept-Encoding": DEFAULT_ACCEPT_ENCODING}
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return headers
    endpoint = _hf_endpoint()
    if _token_allowed(endpoint):
        headers["Authorization"] = f"Bearer {token}"
    elif not _token_warning_shown:
        _token_warning_shown = True
        logger.warning(
            f"HF_TOKEN is not sent to {endpoint}: set "
            "WHICHLLM_HF_TOKEN_TO_ENDPOINT=1 to send it to this mirror "
            "(https only)"
        )
    return headers


def _hf_file_url(repo_id: str, filename: str, revision: str = "main") -> str:
    """URL of a file in a model repository, honouring HF_ENDPOINT."""
    api_url = _hf_api_url("")
    endpoint = api_url[: -len("/api/")]
    return f"{endpoint}/{repo_id}/resolve/{revision}/{filename}"


def _model_list_params(
    limit: int,
    sort: str,
    filter_value: str | None = None,
    search: str | None = None,
) -> dict:
    params = {
        "pipeline_tag": "text-generation",
        "sort": sort,
        "limit": str(limit),
        "expand[]": _MODEL_EXPANDS,
    }
    if filter_value:
        params["filter"] = filter_value
    if search:
        params["search"] = search
    return params


def _append_new_models(
    data_list: list[dict],
    models: list[ModelInfo],
    seen_ids: set[str],
) -> None:
    for data in data_list:
        if data.get("id") not in seen_ids:
            model = _parse_model(data)
            if model:
                models.append(model)
                seen_ids.add(model.id)


async def _fetch_model_list(
    client: httpx.AsyncClient,
    params: dict,
) -> list[dict]:
    resp = await get_with_retries(client, _hf_api_url("models"), params=params)
    resp.raise_for_status()
    return resp.json()


# Name searches that surface uncensored uploads. Abliterated and "heretic"
# fine-tunes are seldom among the most downloaded or trending repositories, so
# the plain listings miss them.
_UNCENSORED_SEARCH_TERMS = ("uncensored", "abliterated", "heretic", "dolphin")
_UNCENSORED_SEARCH_LIMIT = 100


async def _fetch_uncensored_into(
    client: httpx.AsyncClient,
    models: list[ModelInfo],
    seen_ids: set[str],
    report: ModelFetchReport,
    limit: int = _UNCENSORED_SEARCH_LIMIT,
) -> None:
    """Add the most downloaded repositories matching each uncensored marker."""
    for term in _UNCENSORED_SEARCH_TERMS:
        for filter_value in (None, "gguf"):
            try:
                data_list = await _fetch_model_list(
                    client,
                    _model_list_params(
                        limit,
                        sort="downloads",
                        filter_value=filter_value,
                        search=term,
                    ),
                )
            except (httpx.HTTPError, ValueError) as e:
                logger.debug(f"Uncensored search skipped for {term}: {e}")
                report.failed.append(f"uncensored:{term}:{filter_value or 'all'}")
                continue
            _append_new_models(data_list, models, seen_ids)


async def fetch_uncensored_models(
    limit: int = _UNCENSORED_SEARCH_LIMIT,
    report: ModelFetchReport | None = None,
) -> list[ModelInfo]:
    """Search Hugging Face for uncensored, abliterated and heretic uploads."""
    if report is None:
        report = ModelFetchReport()
    models: list[ModelInfo] = []
    async with httpx.AsyncClient(
        timeout=30.0,
        follow_redirects=True,
        headers=_hf_headers(),
    ) as client:
        await _fetch_uncensored_into(client, models, set(), report, limit)
    return models


async def _fetch_frontier_models(
    client: httpx.AsyncClient,
    models: list[ModelInfo],
    seen_ids: set[str],
    report: ModelFetchReport,
) -> None:
    requested = 0
    failed_before = len(report.failed)
    for model_id in _FRONTIER_MODEL_IDS:
        if model_id in seen_ids:
            continue
        requested += 1
        try:
            resp = await get_with_retries(
                client,
                _hf_api_url(f"models/{model_id}"),
                params={"expand[]": _MODEL_DETAIL_EXPANDS},
            )
            if resp.status_code >= 400:
                logger.debug(
                    f"Frontier fetch skipped {model_id}: HTTP {resp.status_code}"
                )
                if resp.status_code in RETRYABLE_STATUS_CODES:
                    report.failed.append(model_id)
                else:
                    report.unavailable.append(model_id)
                continue
            data = resp.json()
        except (httpx.HTTPError, ValueError) as e:
            logger.debug(f"Frontier fetch failed for {model_id}: {e}")
            report.failed.append(model_id)
            continue
        model = _parse_model(data)
        if model:
            models.append(model)
            seen_ids.add(model.id)

    failed = len(report.failed) - failed_before
    if failed:
        logger.warning(
            f"Could not fetch {failed} of {requested} curated recent models "
            "from Hugging Face (rate limit or network error). Recent releases "
            "may be missing; this partial list is cached for 30 minutes."
        )


async def fetch_model_by_id(model_id: str) -> ModelInfo | None:
    """Fetch and parse one exact Hugging Face repository."""
    async with httpx.AsyncClient(
        timeout=30.0,
        follow_redirects=True,
        headers=_hf_headers(),
    ) as client:
        resp = await get_with_retries(
            client,
            _hf_api_url(f"models/{model_id}"),
            params={"expand[]": _MODEL_DETAIL_EXPANDS},
        )
        resp.raise_for_status()
        return _parse_model(resp.json())


async def fetch_models(
    limit: int = 300,
    include_vision: bool = True,
    report: ModelFetchReport | None = None,
) -> list[ModelInfo]:
    """Fetch popular models from HuggingFace Hub.

    Pass ``report`` to learn whether the result is complete.
    """
    if report is None:
        report = ModelFetchReport()
    models: list[ModelInfo] = []

    async with httpx.AsyncClient(
        timeout=30.0,
        follow_redirects=True,
        headers=_hf_headers(),
    ) as client:
        logger.debug(f"Fetching models from HF API (limit={limit})")
        data_list = await _fetch_model_list(
            client, _model_list_params(limit, sort="downloads")
        )
        for data in data_list:
            model = _parse_model(data)
            if model:
                models.append(model)

        logger.debug("Fetching GGUF models from HF API")
        gguf_data_list = await _fetch_model_list(
            client, _model_list_params(limit, sort="downloads", filter_value="gguf")
        )

        seen_ids = {m.id for m in models}
        _append_new_models(gguf_data_list, models, seen_ids)

        logger.debug("Fetching recent GGUF models from HF API")
        recent_data_list = await _fetch_model_list(
            client, _model_list_params(limit, sort="lastModified", filter_value="gguf")
        )
        _append_new_models(recent_data_list, models, seen_ids)

        for filter_value in (None, "gguf"):
            logger.debug(
                f"Fetching trending {filter_value or 'all'} models from HF API"
            )
            try:
                trending_data_list = await _fetch_model_list(
                    client,
                    _model_list_params(
                        limit, sort="trendingScore", filter_value=filter_value
                    ),
                )
            except (httpx.HTTPError, ValueError) as e:
                logger.debug(f"Trending fetch skipped: {e}")
                report.failed.append(f"trending:{filter_value or 'all'}")
                continue
            _append_new_models(trending_data_list, models, seen_ids)

        await _fetch_frontier_models(client, models, seen_ids, report)
        await _fetch_uncensored_into(client, models, seen_ids, report)

        if include_vision:
            for pipeline_tag in ("image-text-to-text",):
                mm_params = {
                    "pipeline_tag": pipeline_tag,
                    "sort": "downloads",
                    "limit": str(limit),
                    "expand[]": _MODEL_EXPANDS,
                }
                logger.debug(f"Fetching {pipeline_tag} models from HF API")
                mm_data_list = await _fetch_model_list(client, mm_params)
                _append_new_models(mm_data_list, models, seen_ids)

    logger.debug(f"Fetched {len(models)} models total")
    return models


async def fetch_model_published_at(model_ids: list[str]) -> dict[str, str]:
    """Fetch published timestamps for specific model IDs."""
    unique_ids = sorted({m for m in model_ids if m})
    if not unique_ids:
        return {}

    async with httpx.AsyncClient(
        timeout=20.0,
        follow_redirects=True,
        headers=_hf_headers(),
    ) as client:
        semaphore = asyncio.Semaphore(_DETAIL_CONCURRENCY)

        async def detail(model_id: str) -> httpx.Response:
            async with semaphore:
                return await get_with_retries(
                    client,
                    _hf_api_url(f"models/{model_id}"),
                    params={"expand[]": ["createdAt", "lastModified"]},
                )

        responses = await asyncio.gather(
            *(detail(model_id) for model_id in unique_ids), return_exceptions=True
        )

    result: dict[str, str] = {}
    for model_id, resp in zip(unique_ids, responses, strict=False):
        if isinstance(resp, Exception):
            logger.debug("Failed to fetch model detail for %s: %s", model_id, resp)
            continue
        if resp.status_code >= 400:
            logger.debug(
                "Failed to fetch model detail for %s: HTTP %s",
                model_id,
                resp.status_code,
            )
            continue
        try:
            data = resp.json()
        except ValueError:
            continue
        published_at = _extract_published_at(data)
        if published_at:
            result[model_id] = published_at
    return result
