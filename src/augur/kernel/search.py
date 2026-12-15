"""Hybrid provider-native and pluggable HTTP SearchProviderPort adapter."""

import asyncio
import html
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Annotated, Final

import httpx
from jezz.guards import IdentifierStr, InstanceGuard, ShortText, jezz_callable
from pydantic_ai.capabilities import WebFetch, WebSearch

from augur.domain import (
    BoundedHttpTimeoutSec,
    FetchedDocument,
    SearchQuery,
    SearchResultItem,
    clamp_http_timeout_sec,
)

type SearchBackendFn = Callable[[SearchQuery], Awaitable[Sequence[SearchResultItem]]]
type GuardedSearchBackend = Annotated[SearchBackendFn, InstanceGuard(Callable)]
type GuardedHttpClient = Annotated[httpx.AsyncClient, InstanceGuard(httpx.AsyncClient)]
type GuardedWebSearch = Annotated[WebSearch[object], InstanceGuard(WebSearch)]
type GuardedWebFetch = Annotated[WebFetch[object], InstanceGuard(WebFetch)]

_TAG_STRIP_RE: Final[re.Pattern[str]] = re.compile(r"<[^>]+>")
_TITLE_EXTRACT_RE: Final[re.Pattern[str]] = re.compile(
    r"<title[^>]*>(.*?)</title>",
    flags=re.IGNORECASE | re.DOTALL,
)
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_MAX_FETCHED_TEXT_CHARS: Final[int] = 60_000


def _validate_http_target_url(raw_url: str) -> httpx.URL:
    cleaned = raw_url.strip()
    parsed = httpx.URL(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.host:
        msg = f"HybridWebSearchAdapter requires absolute http/https URL, got '{raw_url}'."
        raise ValueError(msg)
    return parsed


def _normalize_fetched_body(
    raw_text: str,
    content_type_header: str,
    fallback_url: str,
) -> tuple[str, str, str]:
    lowered_ct = content_type_header.lower()
    media_type = content_type_header.split(";", maxsplit=1)[0].strip() or "text/plain"
    if "html" not in lowered_ct and "<html" not in raw_text[:512].lower():
        clean_plain = raw_text.strip()[:_MAX_FETCHED_TEXT_CHARS] or fallback_url
        return fallback_url[:512], clean_plain, media_type

    title_match = _TITLE_EXTRACT_RE.search(raw_text)
    extracted_title = (
        _WHITESPACE_RE.sub(" ", html.unescape(title_match.group(1))).strip()[:512]
        if title_match is not None
        else ""
    )
    without_tags = _TAG_STRIP_RE.sub(" ", raw_text)
    normalized = _WHITESPACE_RE.sub(" ", html.unescape(without_tags)).strip()
    bounded_text = normalized[:_MAX_FETCHED_TEXT_CHARS] or fallback_url
    return (extracted_title or fallback_url[:512]), bounded_text, "text/plain"


async def _fetch_via_client(
    client: httpx.AsyncClient,
    target_url: httpx.URL,
    user_agent: str,
    clamped_timeout: int,
) -> FetchedDocument:
    req = client.build_request(
        "GET",
        target_url,
        headers={"User-Agent": user_agent, "Accept": "text/html, text/plain;q=0.9, */*;q=0.5"},
        timeout=float(clamped_timeout),
    )
    async with asyncio.timeout(float(clamped_timeout)):
        resp = await client.send(req)
    resp.raise_for_status()
    ct_header = resp.headers.get("content-type", "text/plain")
    title, text_body, norm_media = _normalize_fetched_body(resp.text, ct_header, str(target_url))
    return FetchedDocument(
        url=str(target_url),
        title=title,
        content_text=text_body,
        media_type=norm_media,
    )


class HybridWebSearchAdapter:
    """Pluggable ``SearchProviderPort`` pairing Pydantic AI WebSearch/WebFetch with HTTP fetch."""

    @jezz_callable
    def __init__(
        self,
        *,
        search_backend: GuardedSearchBackend | None = None,
        http_client: GuardedHttpClient | None = None,
        default_timeout_sec: BoundedHttpTimeoutSec = 15,
        user_agent: IdentifierStr = "augur-epistemic-research-0.1",
    ) -> None:
        self._search_backend: SearchBackendFn | None = search_backend
        self._http_client: httpx.AsyncClient | None = http_client
        self._default_timeout_sec: int = clamp_http_timeout_sec(default_timeout_sec)
        self._user_agent: str = user_agent

    @jezz_callable
    async def search(self, query: SearchQuery) -> tuple[SearchResultItem, ...]:
        """Execute bounded discovery against the configured async search backend."""
        effective_timeout = clamp_http_timeout_sec(query.timeout_sec or self._default_timeout_sec)
        if self._search_backend is None:
            return ()
        async with asyncio.timeout(float(effective_timeout)):
            raw_items = await self._search_backend(query)
        return tuple(raw_items)[: query.max_results]

    @jezz_callable
    async def fetch(
        self,
        url: ShortText,
        *,
        timeout_sec: BoundedHttpTimeoutSec = 15,
    ) -> FetchedDocument:
        """Fetch and sanitize ``url`` within a clamped [1, 30]s wall-clock timeout."""
        clamped = clamp_http_timeout_sec(timeout_sec or self._default_timeout_sec)
        target_url = _validate_http_target_url(url)
        if self._http_client is not None:
            return await _fetch_via_client(
                self._http_client,
                target_url,
                self._user_agent,
                clamped,
            )
        async with httpx.AsyncClient(
            timeout=float(clamped),
            follow_redirects=True,
        ) as owned_client:
            return await _fetch_via_client(owned_client, target_url, self._user_agent, clamped)

    @jezz_callable
    def build_agent_capabilities(
        self,
        *,
        prefer_native: bool = True,
    ) -> tuple[GuardedWebSearch, GuardedWebFetch]:
        """Build Pydantic AI ``(WebSearch, WebFetch)`` capabilities with local fallbacks."""
        default_timeout = self._default_timeout_sec

        async def _local_web_search(query: ShortText) -> list[dict[str, str]]:
            hits = await self.search(
                SearchQuery(query_text=query, max_results=5, timeout_sec=default_timeout)
            )
            return [{"url": h.url, "title": h.title, "snippet": h.snippet} for h in hits]

        async def _local_web_fetch(url: ShortText) -> dict[str, str]:
            doc = await self.fetch(url, timeout_sec=default_timeout)
            return {"url": doc.url, "title": doc.title, "content": doc.content_text}

        return (
            WebSearch(native=prefer_native, local=_local_web_search),
            WebFetch(native=prefer_native, local=_local_web_fetch),
        )
