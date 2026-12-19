"""Live arXiv API client with allowlist, retries, and schema validation.

Data source: the public arXiv API at https://export.arxiv.org/api/query
(see https://info.arxiv.org/help/api/index.html). One request per run,
which sits well inside the arXiv API terms of use. No data is bundled
with this project and there is no offline fallback: if the live request
fails, the run fails loudly with a named error.
"""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Sequence

from .errors import (
    ArxivFetchError,
    ArxivParseError,
    ConfigError,
    DisallowedHostError,
    EmptyCatalogueError,
    SchemaValidationError,
)

ALLOWED_HOSTS = frozenset({"export.arxiv.org"})
API_BASE_URL = "https://export.arxiv.org/api/query"
USER_AGENT = "live-arxiv-recommender/1.0 (research catalogue client)"
ATOM_NS = "http://www.w3.org/2005/Atom"
ARXIV_NS = "http://arxiv.org/schemas/atom"
CATEGORY_PATTERN = re.compile(r"^[a-z-]+(\.[A-Z]{2})?$")
ARXIV_ID_PATTERN = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?$")


@dataclass(frozen=True)
class Paper:
    """One validated catalogue entry from the live arXiv API."""

    arxiv_id: str
    title: str
    abstract: str
    authors: tuple[str, ...]
    categories: tuple[str, ...]
    primary_category: str
    published: datetime
    updated: datetime
    url: str

    @property
    def document_text(self) -> str:
        """Text used for content vectors. Title is repeated to weight it."""
        return f"{self.title}. {self.title}. {self.abstract}"


def validate_url(url: str) -> None:
    """Reject any URL outside the https host allowlist."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise DisallowedHostError(
            f"Refusing to fetch {url!r}: scheme must be https and host "
            f"must be one of {sorted(ALLOWED_HOSTS)}"
        )


def build_query_url(categories: Sequence[str], max_results: int) -> str:
    """Build the arXiv API query URL for recent papers in given categories."""
    if not categories:
        raise ConfigError("At least one arXiv category is required")
    for category in categories:
        if not CATEGORY_PATTERN.match(category):
            raise ConfigError(f"Invalid arXiv category name: {category!r}")
    if not 1 <= max_results <= 500:
        raise ConfigError(
            f"max_results must be between 1 and 500, got {max_results}"
        )
    search_query = " OR ".join(f"cat:{category}" for category in categories)
    params = {
        "search_query": search_query,
        "start": "0",
        "max_results": str(max_results),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = f"{API_BASE_URL}?{urllib.parse.urlencode(params)}"
    validate_url(url)
    return url


def _fetch_bytes(
    url: str,
    opener: Callable[..., object],
    sleep: Callable[[float], None],
    retries: int,
    timeout: float,
) -> bytes:
    """Fetch bytes with bounded exponential-backoff retries.

    Retries apply to HTTP 429, HTTP 5xx, and network-level failures.
    Other HTTP errors fail immediately. Exhausting retries raises
    ArxivFetchError - the caller never receives partial or stale data.
    """
    validate_url(url)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        request = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT}
        )
        try:
            with opener(request, timeout=timeout) as response:  # type: ignore[operator]
                return response.read()
        except urllib.error.HTTPError as error:
            last_error = error
            retryable = error.code == 429 or 500 <= error.code < 600
            if not retryable:
                raise ArxivFetchError(
                    f"arXiv API returned HTTP {error.code} for {url} "
                    f"(not retryable)"
                ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
        if attempt < retries:
            sleep(float(2 ** (attempt - 1)))
    raise ArxivFetchError(
        f"arXiv API request failed after {retries} attempts for {url}: "
        f"{last_error}"
    )


def _required_text(entry: ET.Element, tag: str, index: int) -> str:
    element = entry.find(f"{{{ATOM_NS}}}{tag}")
    text = " ".join(element.text.split()) if element is not None and element.text else ""
    if not text:
        raise SchemaValidationError(
            f"Catalogue entry {index} is missing required field {tag!r}"
        )
    return text


def _parse_datetime(value: str, field: str, index: int) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise SchemaValidationError(
            f"Catalogue entry {index} has invalid {field} datetime: {value!r}"
        ) from error
    if parsed.tzinfo is None:
        raise SchemaValidationError(
            f"Catalogue entry {index} has timezone-naive {field}: {value!r}"
        )
    return parsed.astimezone(timezone.utc)


def parse_atom_feed(
    payload: bytes,
) -> tuple[list[Paper], int, int]:
    """Parse and schema-validate an arXiv Atom feed.

    Returns (papers, raw_entry_count, duplicates_removed). Any entry that
    fails validation raises SchemaValidationError - entries are never
    silently skipped. Duplicate arXiv ids (version suffix stripped) keep
    the first occurrence and are counted, not hidden.
    """
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as error:
        raise ArxivParseError(
            f"arXiv API response was not well-formed XML: {error}"
        ) from error

    entries = root.findall(f"{{{ATOM_NS}}}entry")
    papers: list[Paper] = []
    seen_ids: set[str] = set()
    duplicates = 0
    for index, entry in enumerate(entries):
        raw_id = _required_text(entry, "id", index)
        match = ARXIV_ID_PATTERN.search(raw_id)
        if not match:
            raise SchemaValidationError(
                f"Catalogue entry {index} has unrecognised arXiv id: {raw_id!r}"
            )
        arxiv_id = match.group(1)
        if arxiv_id in seen_ids:
            duplicates += 1
            continue
        title = _required_text(entry, "title", index)
        abstract = _required_text(entry, "summary", index)
        published = _parse_datetime(
            _required_text(entry, "published", index), "published", index
        )
        updated = _parse_datetime(
            _required_text(entry, "updated", index), "updated", index
        )
        authors = tuple(
            " ".join(name.text.split())
            for author in entry.findall(f"{{{ATOM_NS}}}author")
            for name in author.findall(f"{{{ATOM_NS}}}name")
            if name.text and name.text.strip()
        )
        if not authors:
            raise SchemaValidationError(
                f"Catalogue entry {index} ({arxiv_id}) has no authors"
            )
        categories = tuple(
            term
            for category in entry.findall(f"{{{ATOM_NS}}}category")
            if (term := category.get("term", "").strip())
        )
        if not categories:
            raise SchemaValidationError(
                f"Catalogue entry {index} ({arxiv_id}) has no categories"
            )
        primary_element = entry.find(f"{{{ARXIV_NS}}}primary_category")
        primary = (
            primary_element.get("term", "").strip()
            if primary_element is not None
            else categories[0]
        )
        if primary not in categories:
            categories = (primary,) + categories
        seen_ids.add(arxiv_id)
        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=title,
                abstract=abstract,
                authors=authors,
                categories=categories,
                primary_category=primary,
                published=published,
                updated=updated,
                url=f"https://arxiv.org/abs/{arxiv_id}",
            )
        )
    if not papers:
        raise EmptyCatalogueError(
            "Live arXiv catalogue returned zero usable papers"
        )
    return papers, len(entries), duplicates


def fetch_catalogue(
    categories: Sequence[str],
    max_results: int,
    opener: Callable[..., object] = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
    retries: int = 3,
    timeout: float = 30.0,
) -> tuple[list[Paper], dict]:
    """Fetch the live catalogue and return papers plus source metadata."""
    if retries < 1:
        raise ConfigError(f"retries must be at least 1, got {retries}")
    url = build_query_url(categories, max_results)
    retrieved_at = datetime.now(timezone.utc)
    payload = _fetch_bytes(url, opener, sleep, retries, timeout)
    papers, raw_count, duplicates = parse_atom_feed(payload)
    metadata = {
        "source": "arXiv API (export.arxiv.org)",
        "source_url": url,
        "retrieved_at_utc": retrieved_at.isoformat(),
        "categories_queried": list(categories),
        "max_results_requested": max_results,
        "raw_entries_returned": raw_count,
        "duplicates_removed": duplicates,
        "papers_in_catalogue": len(papers),
    }
    return papers, metadata
