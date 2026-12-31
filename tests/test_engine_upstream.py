"""The weekly check of engine cards against their upstream repositories."""

from __future__ import annotations

import dataclasses
import datetime as dt
import importlib.util
import sys
from pathlib import Path

import httpx

from whichllm.engines import load_cards


def _load_script():
    path = Path(__file__).parent.parent / "scripts" / "check_engine_upstream.py"
    spec = importlib.util.spec_from_file_location("check_engine_upstream", path)
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks the module up while building the script's classes.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


upstream = _load_script()
BY_ID = {card.id: card for card in load_cards()}
TODAY = dt.date(2026, 11, 9)
# A fixed version, so these tests do not move when the card is refreshed.
OLLAMA = dataclasses.replace(
    BY_ID["ollama"], version="0.40.14", released_at="2026-11-03"
)


def _client(routes: dict[str, object], searches: list[dict] | None = None):
    """A GitHub API stand-in. ``routes`` maps a path to its JSON, a response,
    a ``(request) -> Response`` handler, or None for a 404; every search
    returns ``searches``."""

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/search/repositories":
            return httpx.Response(200, json={"items": searches or []})
        body = routes.get(request.url.path)
        if body is None:
            return httpx.Response(404, json={"message": "Not Found"})
        if callable(body):
            return body(request)
        if isinstance(body, httpx.Response):
            return body
        return httpx.Response(200, json=body)

    return httpx.Client(base_url=upstream.API, transport=httpx.MockTransport(handle))


def _repo(archived=False, pushed="2026-11-01T00:00:00Z"):
    return {"archived": archived, "pushed_at": pushed}


def _release(
    tag,
    date="2026-11-08T12:00:00Z",
    *,
    draft=False,
    prerelease=False,
    html_url=None,
):
    payload = {
        "tag_name": tag,
        "published_at": date,
        "draft": draft,
        "prerelease": prerelease,
    }
    if html_url is not None:
        payload["html_url"] = html_url
    return payload


def test_every_github_card_names_owner_and_repo():
    for card in load_cards():
        if card.github:
            owner, _, repo = card.github.partition("/")
            assert owner and repo, card.id


def test_a_newer_release_puts_the_card_on_the_list():
    card = OLLAMA
    client = _client(
        {
            "/repos/ollama/ollama": _repo(),
            "/repos/ollama/ollama/releases/latest": _release("v0.41.0"),
        }
    )

    reason = upstream.check_card(card, client, TODAY)

    assert reason == (
        f"The card says {card.version} from {card.released_at}. "
        "The latest release is v0.41.0 from 2026-11-08. "
        "Releases: [v0.41.0](https://github.com/ollama/ollama/releases/tag/v0.41.0) "
        "([all releases](https://github.com/ollama/ollama/releases))."
    )


def test_the_same_release_with_a_v_prefix_matches():
    card = OLLAMA
    client = _client(
        {
            "/repos/ollama/ollama": _repo(),
            "/repos/ollama/ollama/releases/latest": _release(f"v{card.version}"),
        }
    )

    assert upstream.check_card(card, client, TODAY) is None


def test_a_build_newer_than_the_stable_release_is_current():
    card = dataclasses.replace(
        BY_ID["llama.cpp"], version="b12069", released_at="2026-11-03"
    )
    path = "/repos/ggml-org/llama.cpp"
    older = _client(
        {path: _repo(), f"{path}/releases/latest": _release("v0.8.0", "2026-10-28")}
    )
    newer = _client(
        {path: _repo(), f"{path}/releases/latest": _release("v0.9.0", "2026-11-08")}
    )

    assert upstream.check_card(card, older, TODAY) is None
    assert "latest release is v0.9.0" in upstream.check_card(card, newer, TODAY)


def test_a_card_that_tracks_minor_versions_ignores_patch_releases():
    card = dataclasses.replace(
        BY_ID["abyss"], version="1.3.129", released_at="2026-11-01"
    )
    path = "/repos/zephel01/Abyss"
    patch = _client({path: _repo(), f"{path}/releases/latest": _release("v1.3.140")})
    minor = _client({path: _repo(), f"{path}/releases/latest": _release("v1.4.0")})

    fresh = dataclasses.replace(card, checked_at="2026-11-01")
    old = dataclasses.replace(card, checked_at="2026-10-01")

    assert card.track == "minor"
    assert upstream.check_card(fresh, patch, TODAY) is None
    assert upstream.check_card(old, patch, TODAY) == (
        "Last checked 2026-10-01, 39 days ago. It follows minor versions, and "
        "the latest release is v1.3.140 from 2026-11-08. "
        "Releases: [v1.3.140](https://github.com/zephel01/Abyss/releases/tag/v1.3.140) "
        "([all releases](https://github.com/zephel01/Abyss/releases))."
    )
    assert "latest release is v1.4.0" in upstream.check_card(fresh, minor, TODAY)


def test_only_the_cards_with_daily_patch_releases_track_minor_versions():
    minor = {c.id for c in load_cards() if c.track == "minor"}

    assert minor == {"abyss", "project-maya"}


def test_a_repository_without_releases_counts_its_last_push():
    card = dataclasses.replace(BY_ID["ik_llama.cpp"], checked_at="2026-11-04")
    path = "/repos/ikawrakow/ik_llama.cpp"

    quiet = _client({path: _repo(pushed="2026-11-03T08:00:00Z")})
    moved = _client({path: _repo(pushed="2026-11-07T08:00:00Z")})

    assert upstream.check_card(card, quiet, TODAY) is None
    assert "last push was on 2026-11-07" in upstream.check_card(card, moved, TODAY)


def test_an_archived_repository_is_reported():
    card = BY_ID["koboldcpp"]
    client = _client({"/repos/LostRuins/koboldcpp": _repo(archived=True)})

    reason = upstream.check_card(card, client, TODAY)

    assert reason == "The repository is archived, but the card says active."


def test_a_card_without_a_repository_waits_until_it_is_stale():
    card = BY_ID["lm-studio"]
    fresh = dataclasses.replace(card, checked_at="2026-10-01")
    stale = dataclasses.replace(card, checked_at="2026-08-01")
    client = _client({})

    assert upstream.check_card(fresh, client, TODAY) is None
    assert "100 days ago" in upstream.check_card(stale, client, TODAY)


def test_young_repositories_leave_out_carded_ones_and_untrusted_text():
    searches = [
        {
            "full_name": "someone/new-engine",
            "stargazers_count": 640,
            "created_at": "2026-11-02T00:00:00Z",
            "description": "Fast MoE runner @maintainer [click](https://x.test) <b>",
        },
        {
            "full_name": "ggml-org/llama.cpp",
            "stargazers_count": 99999,
            "created_at": "2026-11-02T00:00:00Z",
            "description": "already carded",
        },
        {
            "full_name": "bad name/with space",
            "stargazers_count": 500,
            "created_at": "2026-11-02T00:00:00Z",
            "description": None,
        },
    ]
    client = _client({}, searches)

    young = upstream.new_repositories(client, {"ggml-org/llama.cpp"}, TODAY)

    assert [repo.full_name for repo in young] == ["someone/new-engine"]
    assert young[0].description == "Fast MoE runner maintainer click(https//x.test) b"


def test_the_report_lists_cards_and_repositories():
    cards = (OLLAMA, BY_ID["llama.cpp"])
    client = _client(
        {
            "/repos/ollama/ollama": _repo(),
            "/repos/ollama/ollama/releases/latest": _release("v0.41.0"),
            "/repos/ggml-org/llama.cpp": _repo(),
            "/repos/ggml-org/llama.cpp/releases/latest": _release(
                BY_ID["llama.cpp"].version
            ),
        },
        [
            {
                "full_name": "someone/new-engine",
                "stargazers_count": 1234,
                "created_at": "2026-11-02T00:00:00Z",
                "description": "A runner",
            }
        ],
    )

    count, report = upstream.run(client, cards, TODAY)

    assert count == 2
    assert "- **Ollama** (`ollama/ollama`) The card says" in report
    assert "llama.cpp**" not in report
    assert (
        "- [someone/new-engine](https://github.com/someone/new-engine) "
        "1,234 stars, created 2026-11-02. A runner"
    ) in report


def test_nothing_to_report_counts_zero():
    card = OLLAMA
    client = _client(
        {
            "/repos/ollama/ollama": _repo(),
            "/repos/ollama/ollama/releases/latest": _release(card.version),
        }
    )

    count, _ = upstream.run(client, (card,), TODAY)

    assert count == 0


def test_releases_since_card_version_are_linked_and_skip_drafts_and_prereleases():
    card = OLLAMA
    path = "/repos/ollama/ollama"
    client = _client(
        {
            path: _repo(),
            f"{path}/releases/latest": _release("v0.41.2", "2026-11-08T12:00:00Z"),
            f"{path}/releases": [
                _release(
                    "v0.41.2",
                    "2026-11-08T12:00:00Z",
                    html_url="https://github.com/ollama/ollama/releases/tag/v0.41.2",
                ),
                _release("v0.41.2-rc1", "2026-11-07T12:00:00Z", prerelease=True),
                _release("v0.41.2-draft", "2026-11-07T10:00:00Z", draft=True),
                _release(
                    "v0.41.1",
                    "2026-11-05T12:00:00Z",
                    html_url="https://github.com/ollama/ollama/releases/tag/v0.41.1",
                ),
                _release("v0.40.14", "2026-11-03T12:00:00Z"),
                _release("v0.40.13", "2026-11-01T12:00:00Z"),
            ],
        }
    )

    reason = upstream.check_card(card, client, TODAY)

    assert reason == (
        f"The card says {card.version} from {card.released_at}. "
        "The latest release is v0.41.2 from 2026-11-08. "
        "Releases: [v0.41.2](https://github.com/ollama/ollama/releases/tag/v0.41.2), "
        "[v0.41.1](https://github.com/ollama/ollama/releases/tag/v0.41.1) "
        "([all releases](https://github.com/ollama/ollama/releases))."
    )


def test_releases_since_card_version_are_capped_at_five():
    card = OLLAMA
    path = "/repos/ollama/ollama"
    releases = [
        _release(f"v0.41.{n}", f"2026-11-0{4 + (n // 2)}T12:00:00Z")
        for n in range(8, 0, -1)
    ] + [_release("v0.40.14", "2026-11-03T12:00:00Z")]
    client = _client(
        {
            path: _repo(),
            f"{path}/releases/latest": _release("v0.41.8", "2026-11-08T12:00:00Z"),
            f"{path}/releases": releases,
        }
    )

    reason = upstream.check_card(card, client, TODAY)

    assert reason == (
        f"The card says {card.version} from {card.released_at}. "
        "The latest release is v0.41.8 from 2026-11-08. "
        "Releases: "
        "[v0.41.8](https://github.com/ollama/ollama/releases/tag/v0.41.8), "
        "[v0.41.7](https://github.com/ollama/ollama/releases/tag/v0.41.7), "
        "[v0.41.6](https://github.com/ollama/ollama/releases/tag/v0.41.6), "
        "[v0.41.5](https://github.com/ollama/ollama/releases/tag/v0.41.5), "
        "[v0.41.4](https://github.com/ollama/ollama/releases/tag/v0.41.4), "
        "... ([all releases](https://github.com/ollama/ollama/releases))."
    )


def test_releases_stop_before_card_released_at_when_tag_is_absent():
    card = dataclasses.replace(
        BY_ID["llama.cpp"], version="b12069", released_at="2026-11-03"
    )
    path = "/repos/ggml-org/llama.cpp"
    client = _client(
        {
            path: _repo(),
            f"{path}/releases/latest": _release("v0.9.1", "2026-11-08T12:00:00Z"),
            f"{path}/releases": [
                _release("v0.9.1", "2026-11-08T12:00:00Z"),
                _release("v0.9.0", "2026-11-05T12:00:00Z"),
                _release("v0.8.0", "2026-10-28T12:00:00Z"),
            ],
        }
    )

    reason = upstream.check_card(card, client, TODAY)

    assert (
        "Releases: "
        "[v0.9.1](https://github.com/ggml-org/llama.cpp/releases/tag/v0.9.1), "
        "[v0.9.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.9.0) "
        "([all releases](https://github.com/ggml-org/llama.cpp/releases))."
    ) in reason
    assert "v0.8.0" not in reason


def test_card_without_version_links_up_to_five_recent_releases():
    card = dataclasses.replace(OLLAMA, version=None, released_at=None)
    path = "/repos/ollama/ollama"
    releases = [
        _release(f"v0.41.{n}", f"2026-11-0{n}T12:00:00Z") for n in range(6, 0, -1)
    ]
    client = _client(
        {
            path: _repo(),
            f"{path}/releases/latest": _release("v0.41.6", "2026-11-06T12:00:00Z"),
            f"{path}/releases": releases,
        }
    )

    reason = upstream.check_card(card, client, TODAY)

    assert (
        "The card has no version. The latest release is v0.41.6 from 2026-11-06."
        in reason
    )
    assert "[v0.41.6]" in reason
    assert "[v0.41.2]" in reason
    assert "[v0.41.1]" not in reason
    assert (
        ", ... ([all releases](https://github.com/ollama/ollama/releases))." in reason
    )


def test_releases_paginate_past_prereleases_to_find_stable_releases():
    card = dataclasses.replace(
        BY_ID["llama.cpp"], version="1.1.0", released_at="2026-10-01"
    )
    path = "/repos/ggml-org/llama.cpp"
    seen_params: list[tuple[str | None, str | None]] = []

    def releases_handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(
            (request.url.params.get("per_page"), request.url.params.get("page"))
        )
        page = int(request.url.params.get("page", "1"))
        if page == 1:
            return httpx.Response(
                200,
                json=[
                    _release(f"b{13000 - i}", "2026-11-08T12:00:00Z", prerelease=True)
                    for i in range(upstream.RELEASES_PER_PAGE)
                ],
            )
        return httpx.Response(
            200,
            json=[
                _release("v1.2.0", "2026-11-07T12:00:00Z"),
                _release("v1.1.1", "2026-10-20T12:00:00Z"),
                _release("v1.1.0", "2026-10-01T12:00:00Z"),
            ],
        )

    client = _client(
        {
            path: _repo(),
            f"{path}/releases/latest": _release("v1.2.0", "2026-11-07T12:00:00Z"),
            f"{path}/releases": releases_handler,
        }
    )

    reason = upstream.check_card(card, client, TODAY)

    assert seen_params == [("100", "1"), ("100", "2")]
    assert (
        "Releases: "
        "[v1.2.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0), "
        "[v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) "
        "([all releases](https://github.com/ggml-org/llama.cpp/releases))."
    ) in reason


def test_releases_set_has_more_when_page_limit_is_exhausted():
    card = dataclasses.replace(
        BY_ID["llama.cpp"], version="1.1.0", released_at="2026-10-01"
    )
    path = "/repos/ggml-org/llama.cpp"
    pages_requested: list[int] = []

    def releases_handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params.get("page", "1"))
        pages_requested.append(page)
        return httpx.Response(
            200,
            json=[
                _release(
                    f"b{13000 - page * 100 - i}",
                    "2026-11-08T12:00:00Z",
                    prerelease=True,
                )
                for i in range(upstream.RELEASES_PER_PAGE)
            ],
        )

    client = _client(
        {
            path: _repo(),
            f"{path}/releases/latest": _release("v1.2.0", "2026-11-07T12:00:00Z"),
            f"{path}/releases": releases_handler,
        }
    )

    reason = upstream.check_card(card, client, TODAY)

    assert pages_requested == list(range(1, upstream.MAX_RELEASE_PAGES + 1))
    assert (
        "Releases: "
        "[v1.2.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0), "
        "... ([all releases](https://github.com/ggml-org/llama.cpp/releases))."
    ) in reason


def test_releases_http_error_falls_back_to_latest():
    card = OLLAMA
    path = "/repos/ollama/ollama"
    server_error = _client(
        {
            path: _repo(),
            f"{path}/releases/latest": _release("v0.41.0"),
            f"{path}/releases": httpx.Response(500, json={"message": "Server Error"}),
        }
    )

    def raise_network_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection failed", request=request)

    network_error = _client(
        {
            path: _repo(),
            f"{path}/releases/latest": _release("v0.41.0"),
            f"{path}/releases": raise_network_error,
        }
    )

    expected = (
        f"The card says {card.version} from {card.released_at}. "
        "The latest release is v0.41.0 from 2026-11-08. "
        "Releases: [v0.41.0](https://github.com/ollama/ollama/releases/tag/v0.41.0) "
        "([all releases](https://github.com/ollama/ollama/releases))."
    )
    assert upstream.check_card(card, server_error, TODAY) == expected
    assert upstream.check_card(card, network_error, TODAY) == expected
