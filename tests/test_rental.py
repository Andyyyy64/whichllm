"""``whichllm plan --rent``: cloud GPUs that hold a model, with hourly prices."""

from __future__ import annotations

import json
from io import StringIO

import httpx
import pytest
from rich.console import Console
from typer.testing import CliRunner

from whichllm.cli import app
from whichllm.engine.rental import MAX_OPTIONS, rental_options
from whichllm.hardware import rental_prices
from whichllm.hardware.rental_prices import (
    PRICES_URL,
    RentalPrice,
    RentalPricesError,
    fetch_rental_prices,
)
from whichllm.models.fetcher import models_to_dicts
from whichllm.models.types import ModelInfo


def _row(gpu: str, vram_gb: float, usd: float, **extra) -> dict:
    return {
        "gpu": gpu,
        "slug": gpu.lower().replace(" ", "-"),
        "vram_gb": vram_gb,
        "cheapest_usd_hr": usd,
        "cheapest_provider": "Some Cloud",
        "cheapest_shared_gpu": False,
        **extra,
    }


def _price(gpu: str, vram_gb: float, usd: float) -> RentalPrice:
    return RentalPrice(gpu, vram_gb, usd, "Some Cloud", "https://example.com")


def _model(parameter_count: int = 32_000_000_000) -> ModelInfo:
    return ModelInfo(
        id="org/Test-32B",
        family_id="test-32b",
        name="Test-32B",
        parameter_count=parameter_count,
        architecture="llama",
        context_length=32768,
    )


@pytest.fixture
def answer(monkeypatch):
    """Serve one canned answer for the price list and record the requests."""

    def serve(status: int = 200, **kwargs) -> list[dict]:
        requests: list[dict] = []

        def fake_get(url, **options):
            requests.append({"url": url, **options})
            return httpx.Response(status, request=httpx.Request("GET", url), **kwargs)

        monkeypatch.setattr(rental_prices.httpx, "get", fake_get)
        return requests

    return serve


@pytest.fixture
def cached_model(monkeypatch):
    monkeypatch.setattr(
        "whichllm.models.cache.load_cache",
        lambda **_kwargs: models_to_dicts([_model()]),
    )


@pytest.fixture
def printed(monkeypatch) -> StringIO:
    import whichllm.output._console as console_mod

    out = StringIO()
    monkeypatch.setattr(
        console_mod, "console", Console(file=out, force_terminal=False, width=120)
    )
    return out


def test_request_does_not_say_what_is_planned(answer):
    requests = answer(json={"gpus": [_row("RTX 4090", 24, 0.3)]})

    fetch_rental_prices()

    assert len(requests) == 1
    assert requests[0]["url"] == PRICES_URL
    assert requests[0]["params"] == {"single_gpu": "true"}


def test_shared_card_uses_the_lowest_whole_card(answer):
    answer(
        json={
            "updated_at": "2026-12-27T13:13:21+00:00",
            "gpus": [
                _row(
                    "RTX 5090",
                    32,
                    0.27,
                    cheapest_shared_gpu=True,
                    cheapest_whole_gpu={"provider": "Whole Cloud", "usd_hr": 0.34},
                ),
                _row("H200", 141, 2.75, cheapest_shared_gpu=True),
            ],
        }
    )

    result = fetch_rental_prices()

    assert result.updated_at == "2026-12-27T13:13:21+00:00"
    assert [(p.gpu, p.cloud, p.usd_per_hour) for p in result.prices] == [
        ("RTX 5090", "Whole Cloud", 0.34)
    ]


def test_unusable_rows_are_skipped(answer):
    answer(
        json={
            "gpus": [
                None,
                _row("RTX 3090", 24, None),
                _row("RTX 3090", 24, 0),
                _row("RTX 3090", None, 0.2),
                _row("RTX 3090", 24, 0.2, slug="../login"),
                _row("RTX 3090", 24, 0.2, cheapest_provider=None),
                _row("RTX 4090", 24, 0.3),
            ]
        }
    )

    assert [p.gpu for p in fetch_rental_prices().prices] == ["RTX 4090"]


@pytest.mark.parametrize(
    "status, body",
    [
        (503, {"json": {}}),
        (200, {"text": "<html>"}),
        (200, {"json": []}),
        (200, {"json": {"gpus": []}}),
    ],
)
def test_unreadable_answer_raises_one_error(answer, status, body):
    answer(status, **body)

    with pytest.raises(RentalPricesError):
        fetch_rental_prices()


def test_options_hold_the_model_and_get_faster_with_price():
    options = rental_options(
        _model(),
        4096,
        "Q4_K_M",
        [
            _price("H100 SXM", 80, 1.48),
            _price("RTX 4060", 8, 0.08),  # too small
            _price("A5000", 24, 0.40),  # dearer and slower than the RTX 3090
            _price("P40", 24, 0.10),  # the RTX 3090 costs hardly more
            _price("RTX 3090", 24, 0.11),
            _price("RTX 5090", 32, 0.34),
        ],
    )

    assert [o.price.gpu for o in options][:2] == ["RTX 3090", "RTX 5090"]
    speeds = [o.estimated_tok_per_sec for o in options]
    assert speeds == sorted(speeds)
    assert "A5000" not in [o.price.gpu for o in options]


def test_options_keep_the_cheapest_few():
    prices = [
        _price("RTX 3060 Ti", 8, 0.04),
        _price("RTX 3070 Ti", 8, 0.07),
        _price("RTX 3090", 24, 0.11),
        _price("A100 40GB", 40, 0.42),
        _price("A100 80GB", 80, 0.80),
        _price("H100 SXM", 80, 1.48),
        _price("H200", 141, 3.00),
    ]

    options = rental_options(_model(3_000_000_000), 4096, "Q4_K_M", prices)

    assert options[0].price.gpu == "RTX 3060 Ti"
    assert len(options) <= MAX_OPTIONS


def test_plan_reads_no_prices_without_the_option(answer, cached_model, printed):
    requests = answer(json={"gpus": [_row("RTX 4090", 24, 0.3)]})

    result = CliRunner().invoke(app, ["plan", "org/Test-32B"])

    assert result.exit_code == 0
    assert requests == []
    assert "Cloud GPUs" not in printed.getvalue()


def test_plan_rent_lists_prices(answer, cached_model, printed):
    answer(
        json={
            "updated_at": "2026-12-27T13:13:21+00:00",
            "gpus": [_row("RTX 4090", 24, 0.3), _row("RTX 4060", 8, 0.08)],
        }
    )

    result = CliRunner().invoke(app, ["plan", "org/Test-32B", "--rent"])

    assert result.exit_code == 0
    rental = printed.getvalue().split("Cloud GPUs that hold it")[1]
    assert "RTX 4090" in rental
    assert "$0.30/hr" in rental
    assert "2026-12-27 13:13 UTC" in rental
    assert "RTX 4060" not in rental


def test_plan_rent_says_when_no_gpu_holds_the_model(answer, cached_model, printed):
    answer(json={"gpus": [_row("RTX 4060", 8, 0.08)]})

    result = CliRunner().invoke(app, ["plan", "org/Test-32B", "--rent"])

    assert result.exit_code == 0
    assert "No single GPU for rent holds this model" in printed.getvalue()


def test_plan_is_still_printed_when_prices_cannot_be_read(
    answer, cached_model, printed
):
    answer(503)

    result = CliRunner().invoke(app, ["plan", "org/Test-32B", "--rent"])

    assert result.exit_code == 0
    assert "GPU Compatibility" in printed.getvalue()
    assert "Could not read rental prices: HTTP 503" in printed.getvalue()


@pytest.mark.parametrize("status, error", [(200, None), (503, "HTTP 503")])
def test_plan_rent_json(answer, cached_model, printed, status, error):
    answer(status, json={"gpus": [_row("RTX 4090", 24, 0.3)]})

    result = CliRunner().invoke(app, ["plan", "org/Test-32B", "--rent", "--json"])

    assert result.exit_code == 0
    rental = json.loads(printed.getvalue())["rental"]
    assert rental["error"] == error
    assert [(g["name"], g["usd_per_hour"]) for g in rental["gpus"]] == (
        [] if error else [("RTX 4090", 0.3)]
    )
