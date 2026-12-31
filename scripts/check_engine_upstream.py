"""Compare every engine card with its upstream repository.

Asks GitHub for each card's latest release and whether the repository is
archived, and writes a Markdown list of the cards that need a fresh look. It
also lists young repositories under inference topics that no card covers yet,
so a new engine shows up before someone asks for it. The weekly workflow keeps
that list in one issue. Nothing here edits a card. A person re-reads the
sources and updates it.

Usage:
    uv run --locked python scripts/check_engine_upstream.py --out report.md
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import httpx

from whichllm.engines.cards import EngineCard, load_cards

API = "https://api.github.com"
# A card with no repository to compare is re-checked by hand this often.
STALE_DAYS = 60
# A card that tracks minor versions is re-read this often, whatever patch
# releases its upstream has shipped since.
MINOR_TRACK_DAYS = 30
# Young repositories are created this recently and have this many stars.
NEW_REPO_DAYS = 14
NEW_REPO_MIN_STARS = 100
NEW_REPO_LIMIT = 15
# Cap per-card release links so chatty upstreams do not flood the issue.
MAX_RELEASE_LINKS = 5
RELEASES_PER_PAGE = 100
MAX_RELEASE_PAGES = 5
TOPICS = ("llm-inference", "inference-engine", "llm-serving", "gguf", "llama-cpp")

_FULL_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
# Repository descriptions are untrusted. Keeping words and plain punctuation
# means nothing in one can mention a user, add a link or format the issue.
_UNSAFE_RE = re.compile(r"[^\w\s.,;!?'\"/()+-]")
_MAX_DESCRIPTION = 140


@dataclass(frozen=True)
class Release:
    tag: str
    date: str
    url: str = ""


@dataclass(frozen=True)
class Repository:
    full_name: str
    stars: int
    created: str
    description: str


def _day(stamp: str) -> str:
    return stamp[:10]


def _version(tag: str) -> str:
    return tag[1:] if tag[:1] in ("v", "V") else tag


def _minor(tag: str) -> str:
    return ".".join(_version(tag).split(".")[:2])


def _clean(text: str | None) -> str:
    text = " ".join(_UNSAFE_RE.sub("", text or "").split())
    if len(text) > _MAX_DESCRIPTION:
        text = text[: _MAX_DESCRIPTION - 3].rstrip() + "..."
    return text


def _release_url(repo: str, tag: str, html_url: str | None = None) -> str:
    if html_url:
        return html_url
    return f"https://github.com/{repo}/releases/tag/{quote(tag, safe='')}"


def latest_release(client: httpx.Client, repo: str) -> Release | None:
    reply = client.get(f"/repos/{repo}/releases/latest")
    if reply.status_code == 404:
        return None
    reply.raise_for_status()
    data = reply.json()
    tag = data["tag_name"]
    return Release(
        tag=tag,
        date=_day(data["published_at"]),
        url=_release_url(repo, tag, data.get("html_url")),
    )


def releases_since(
    client: httpx.Client, repo: str, card: EngineCard, latest: Release
) -> tuple[list[Release], bool]:
    """Newest non-draft, non-prerelease releases since the card's version.

    Returns ``(releases, has_more)`` where ``releases`` is capped at
    ``MAX_RELEASE_LINKS``. Paginates up to ``MAX_RELEASE_PAGES`` pages so
    repositories with frequent prereleases still find stable releases. Falls
    back to ``[latest]`` if the releases list is unavailable or empty.
    """
    found: list[Release] = []
    has_more = False
    reached_end = False

    for page in range(1, MAX_RELEASE_PAGES + 1):
        try:
            reply = client.get(
                f"/repos/{repo}/releases",
                params={"per_page": RELEASES_PER_PAGE, "page": page},
            )
            if reply.status_code == 404:
                return (found, True) if found else ([latest], False)
            reply.raise_for_status()
        except httpx.HTTPError:
            return (found, True) if found else ([latest], False)

        items = reply.json()
        if not items:
            reached_end = True
            break

        for item in items:
            if item.get("draft") or item.get("prerelease"):
                continue
            tag = item.get("tag_name") or ""
            if not tag:
                continue
            stamp = item.get("published_at") or item.get("created_at") or ""
            date = _day(stamp)
            if card.version is not None and _version(tag) == _version(card.version):
                reached_end = True
                break
            if card.released_at is not None and date and date < card.released_at:
                reached_end = True
                break
            if len(found) == MAX_RELEASE_LINKS:
                has_more = True
                reached_end = True
                break
            found.append(
                Release(
                    tag=tag,
                    date=date,
                    url=_release_url(repo, tag, item.get("html_url")),
                )
            )

        if reached_end:
            break
        if len(items) < RELEASES_PER_PAGE:
            reached_end = True
            break
    else:
        has_more = True

    if not found:
        return [latest], has_more
    return found, has_more


def _format_releases(repo: str, releases: list[Release], has_more: bool) -> str:
    links = ", ".join(f"[{r.tag}]({r.url})" for r in releases)
    all_url = f"https://github.com/{repo}/releases"
    suffix = (
        f", ... ([all releases]({all_url}))"
        if has_more
        else f" ([all releases]({all_url}))"
    )
    return f"Releases: {links}{suffix}."


def check_card(card: EngineCard, client: httpx.Client, today: dt.date) -> str | None:
    """Why the card needs a fresh look, or None when it matches upstream."""
    if card.github is None:
        age = (today - dt.date.fromisoformat(card.checked_at)).days
        if age < STALE_DAYS:
            return None
        return (
            f"Last checked {card.checked_at}, {age} days ago, with no repository "
            "to compare. Re-read its sources by hand."
        )
    reply = client.get(f"/repos/{card.github}")
    reply.raise_for_status()
    repo = reply.json()
    if repo.get("archived") and card.status != "archived":
        return f"The repository is archived, but the card says {card.status}."
    release = latest_release(client, card.github)
    if release is None:
        if card.version is not None:
            return f"The card says {card.version}, but the repository has no release."
        pushed = _day(repo["pushed_at"])
        if pushed > card.checked_at:
            return (
                f"No releases. The last push was on {pushed}, after the card "
                f"was checked on {card.checked_at}."
            )
        return None
    if card.version is None:
        recent, has_more = releases_since(client, card.github, card, release)
        return (
            f"The card has no version. The latest release is {release.tag} "
            f"from {release.date}. {_format_releases(card.github, recent, has_more)}"
        )
    if _version(release.tag) == _version(card.version):
        return None
    # GitHub's latest release skips prereleases. llama.cpp tags a prerelease
    # build (b12069) many times a day and a stable release (v0.8.0) every few
    # weeks, so a card that names a build newer than that release is current.
    if card.released_at is not None and card.released_at >= release.date:
        return None
    if card.track == "minor" and _minor(release.tag) == _minor(card.version):
        # Abyss ships several patch releases a day, which would list its card
        # every week. Its patches still add models, so the card comes due by age.
        age = (today - dt.date.fromisoformat(card.checked_at)).days
        if age < MINOR_TRACK_DAYS:
            return None
        recent, has_more = releases_since(client, card.github, card, release)
        return (
            f"Last checked {card.checked_at}, {age} days ago. It follows minor "
            f"versions, and the latest release is {release.tag} from {release.date}. "
            f"{_format_releases(card.github, recent, has_more)}"
        )
    since = f" from {card.released_at}" if card.released_at else ""
    recent, has_more = releases_since(client, card.github, card, release)
    return (
        f"The card says {card.version}{since}. The latest release is "
        f"{release.tag} from {release.date}. "
        f"{_format_releases(card.github, recent, has_more)}"
    )


def new_repositories(
    client: httpx.Client, known: set[str], today: dt.date
) -> list[Repository]:
    """Young, starred repositories under inference topics that no card covers."""
    since = (today - dt.timedelta(days=NEW_REPO_DAYS)).isoformat()
    found: dict[str, Repository] = {}
    for topic in TOPICS:
        query = f"topic:{topic} created:>={since} stars:>={NEW_REPO_MIN_STARS}"
        reply = client.get(
            "/search/repositories",
            params={"q": query, "sort": "stars", "order": "desc", "per_page": 30},
        )
        reply.raise_for_status()
        for item in reply.json().get("items", []):
            name = item.get("full_name") or ""
            if not _FULL_NAME_RE.fullmatch(name) or name.lower() in known:
                continue
            found[name.lower()] = Repository(
                full_name=name,
                stars=int(item["stargazers_count"]),
                created=_day(item["created_at"]),
                description=_clean(item.get("description")),
            )
    ranked = sorted(found.values(), key=lambda r: (-r.stars, r.full_name.lower()))
    return ranked[:NEW_REPO_LIMIT]


def render(
    behind: list[tuple[EngineCard, str]], young: list[Repository], today: dt.date
) -> str:
    lines = [
        f"The weekly engine check on {today.isoformat()} found these. Re-read a "
        "card's sources, update the card and its `checked_at`, and the next run "
        "drops it from this list. The issue closes when nothing is left.",
    ]
    if behind:
        lines += ["", "## Cards", ""]
        for card, reason in behind:
            where = f" (`{card.github}`)" if card.github else ""
            lines.append(f"- **{card.name}**{where} {reason}")
    if young:
        lines += [
            "",
            "## Young repositories",
            "",
            f"Created in the last {NEW_REPO_DAYS} days under "
            f"{', '.join(f'`{t}`' for t in TOPICS)}, with at least "
            f"{NEW_REPO_MIN_STARS} stars and no card yet.",
            "",
        ]
        for repo in young:
            about = f" {repo.description}" if repo.description else ""
            lines.append(
                f"- [{repo.full_name}](https://github.com/{repo.full_name}) "
                f"{repo.stars:,} stars, created {repo.created}.{about}"
            )
    return "\n".join(lines) + "\n"


def run(
    client: httpx.Client, cards: tuple[EngineCard, ...], today: dt.date
) -> tuple[int, str]:
    """How many items need a look, and the report listing them."""
    behind = []
    for card in cards:
        reason = check_card(card, client, today)
        if reason is not None:
            behind.append((card, reason))
    known = {card.github.lower() for card in cards if card.github}
    young = new_repositories(client, known, today)
    return len(behind) + len(young), render(behind, young, today)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="report file")
    args = parser.parse_args(argv)
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    today = dt.datetime.now(dt.timezone.utc).date()
    with httpx.Client(base_url=API, headers=headers, timeout=30) as client:
        count, report = run(client, load_cards(), today)
    args.out.write_text(report, encoding="utf-8")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"count={count}\n")
    print(f"{count} item(s) to look at, written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
