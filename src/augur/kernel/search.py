"""Hybrid provider-native and built-in HTML SearchProviderPort adapter with SSRF guards."""

import asyncio
import codecs
import html
import ipaddress
import re
import socket
import urllib.parse
from collections.abc import Awaitable, Callable, Sequence
from typing import Annotated, Final

import httpx
from jezz.guards import IdentifierStr, InstanceGuard, LoopBudget, ShortText, jezz_callable
from pydantic import Field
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
type BoundedResponseBytes = Annotated[int, Field(ge=1_024, le=524_288)]

_HTML_COMMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"<!--.*?(?:-->|\Z)",
    flags=re.DOTALL,
)
_SELF_CLOSING_SCRIPT_STYLE_RE: Final[re.Pattern[str]] = re.compile(
    r"""<(?:script|style)\b(?:[^>"'/]|/(?!\s*>)|"[^"]*"|'[^']*')*/\s*>""",
    flags=re.IGNORECASE,
)
_PAIRED_SCRIPT_STYLE_RE: Final[re.Pattern[str]] = re.compile(
    r"""<(script|style)\b(?:[^>"']|"[^"]*"|'[^']*')*>.*?</\1\s*>""",
    flags=re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_SCRIPT_STYLE_RE: Final[re.Pattern[str]] = re.compile(
    r"""<(?:script|style)\b(?:[^>"']|"[^"]*"|'[^']*')*>.*\Z""",
    flags=re.IGNORECASE | re.DOTALL,
)
_TAG_STRIP_RE: Final[re.Pattern[str]] = re.compile(
    r"""<(?:/?[A-Za-z]|!|\?)(?:[^>"']|"[^"]*"|'[^']*')*>""",
)
_TITLE_EXTRACT_RE: Final[re.Pattern[str]] = re.compile(
    r"<title[^>]*>(.*?)</title>",
    flags=re.IGNORECASE | re.DOTALL,
)
_ANCHOR_ELEMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"<a\b([^>]*)>(.*?)</a>",
    flags=re.IGNORECASE | re.DOTALL,
)
_SNIPPET_ELEMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"<(?:a|div|td|span)\b[^>]*\bclass\s*=\s*[\"'][^\"']*"
    r"\b(?:result__snippet|result-snippet)\b[^\"']*[\"'][^>]*>(.*?)</(?:a|div|td|span)>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HREF_ATTR_RE: Final[re.Pattern[str]] = re.compile(
    r'\bhref\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s>]+))',
    flags=re.IGNORECASE,
)
_CLASS_ATTR_RE: Final[re.Pattern[str]] = re.compile(
    r'\bclass\s*=\s*(?:"([^"]*)"|\'([^\']*)\')',
    flags=re.IGNORECASE,
)
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_DIRECT_URL_RE: Final[re.Pattern[str]] = re.compile(r"https?://[^\s<>\"')\]]+")
_OBFUSCATED_IP_LABEL_RE: Final[re.Pattern[str]] = re.compile(r"^(?:0x[0-9a-f]+|[0-9]+)$")
_FORBIDDEN_HOST_SUFFIXES: Final[tuple[str, ...]] = (".localhost", ".local", ".internal")
_REDIRECT_STATUS_CODES: Final[frozenset[int]] = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECT_HOPS: Final[int] = 5
_MAX_RESPONSE_BYTES: Final[int] = 524_288
_MAX_FETCHED_TEXT_CHARS: Final[int] = 60_000
_DDG_HTML_LITE_ENDPOINT: Final[str] = "https://html.duckduckgo.com/html/"


def _is_public_single_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        addr.is_global
        and not addr.is_loopback
        and not addr.is_private
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_unspecified
        and not addr.is_reserved
    )


def _is_public_global_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None and not _is_public_single_ip(addr.ipv4_mapped):
            return False
        if addr.sixtofour is not None and not _is_public_single_ip(addr.sixtofour):
            return False
        if addr.teredo is not None:
            server_ip, client_ip = addr.teredo
            if not (_is_public_single_ip(server_ip) and _is_public_single_ip(client_ip)):
                return False
    return _is_public_single_ip(addr)


def _assert_valid_hostname_or_ip_literal(raw_host: str, raw_url: str) -> tuple[str, bool]:
    if "%" in raw_host:
        msg = f"Refusing zone-scoped or malformed host in '{raw_url}' (INV-014)."
        raise ValueError(msg)
    norm_host = raw_host.rstrip(".").lower()
    if not norm_host or any(ord(ch) <= 32 or ord(ch) == 127 for ch in norm_host):
        msg = f"Refusing empty or control-character host in '{raw_url}'."
        raise ValueError(msg)
    if norm_host == "localhost" or norm_host.endswith(_FORBIDDEN_HOST_SUFFIXES):
        msg = f"Refusing non-public hostname '{norm_host}' in '{raw_url}' (INV-014)."
        raise ValueError(msg)
    try:
        addr = ipaddress.ip_address(norm_host)
    except ValueError:
        labels = norm_host.split(".")
        has_bad_label = (
            any(not lbl for lbl in labels)
            or all(_OBFUSCATED_IP_LABEL_RE.fullmatch(lbl) is not None for lbl in labels)
            or _OBFUSCATED_IP_LABEL_RE.fullmatch(labels[-1]) is not None
        )
        if has_bad_label:
            msg = f"Refusing obfuscated IP literal or numeric host '{norm_host}' in '{raw_url}'."
            raise ValueError(msg) from None
        return norm_host, False
    if not _is_public_global_ip(addr):
        msg = f"Refusing non-global IP literal '{addr}' in '{raw_url}' (INV-014)."
        raise ValueError(msg)
    return norm_host, True


async def _assert_dns_resolves_to_global_ips(
    norm_host: str,
    port: int,
    raw_url: str,
    *,
    require_resolvable_dns: bool,
) -> None:
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            norm_host,
            port,
            type=socket.SOCK_STREAM,
        )
    except OSError as exc:
        if require_resolvable_dns:
            msg = f"DNS resolution failed for host '{norm_host}' in '{raw_url}': {exc}"
            raise ValueError(msg) from exc
        return
    if not infos:
        msg = f"DNS resolution returned zero addresses for host '{norm_host}' in '{raw_url}'."
        raise ValueError(msg)
    for _family, _socktype, _proto, _canon, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%", maxsplit=1)[0]
        resolved_addr = ipaddress.ip_address(raw_ip)
        if not _is_public_global_ip(resolved_addr):
            msg = (
                f"Refusing URL '{raw_url}': host '{norm_host}' resolved to non-global IP "
                f"'{resolved_addr}' (INV-014)."
            )
            raise ValueError(msg)


async def _validate_http_target_url(
    raw_url: str,
    *,
    require_resolvable_dns: bool = True,
) -> httpx.URL:
    cleaned = raw_url.strip()
    try:
        parsed = httpx.URL(cleaned)
    except httpx.InvalidURL as exc:
        msg = f"HybridWebSearchAdapter requires valid http/https URL, got '{raw_url}'."
        raise ValueError(msg) from exc
    if parsed.scheme not in {"http", "https"} or not parsed.host:
        msg = f"HybridWebSearchAdapter requires absolute http/https URL, got '{raw_url}'."
        raise ValueError(msg)
    if parsed.username or parsed.password:
        msg = f"Refusing embedded userinfo credentials in target URL '{raw_url}'."
        raise ValueError(msg)
    norm_host, is_ip_literal = _assert_valid_hostname_or_ip_literal(parsed.host, raw_url)
    if not is_ip_literal:
        effective_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        await _assert_dns_resolves_to_global_ips(
            norm_host,
            effective_port,
            raw_url,
            require_resolvable_dns=require_resolvable_dns,
        )
    return parsed


def _clean_html_fragment(fragment: str) -> str:
    without_comments = _HTML_COMMENT_RE.sub(" ", fragment)
    without_self_closing = _SELF_CLOSING_SCRIPT_STYLE_RE.sub(" ", without_comments)
    without_blocks = _PAIRED_SCRIPT_STYLE_RE.sub(" ", without_self_closing)
    without_unclosed = _UNCLOSED_SCRIPT_STYLE_RE.sub(" ", without_blocks)
    without_tags = _TAG_STRIP_RE.sub(" ", without_unclosed)
    return _WHITESPACE_RE.sub(" ", html.unescape(without_tags)).strip()


def _normalize_fetched_body(
    raw_text: str,
    content_type_header: str,
    fallback_url: str,
) -> tuple[str, str, str]:
    lowered_ct = content_type_header.lower()
    media_type = content_type_header.split(";", maxsplit=1)[0].strip() or "text/plain"
    if "html" not in lowered_ct and "<html" not in raw_text[:512].lower():
        clean_plain = raw_text.strip()[:_MAX_FETCHED_TEXT_CHARS]
        return fallback_url[:512], clean_plain, media_type

    title_match = _TITLE_EXTRACT_RE.search(raw_text)
    extracted_title = _clean_html_fragment(title_match.group(1))[:512] if title_match else ""
    bounded_text = _clean_html_fragment(raw_text)[:_MAX_FETCHED_TEXT_CHARS]
    return (extracted_title or fallback_url[:512]), bounded_text, "text/plain"


def _decode_bounded_body(raw_bytes: bytes, encoding: str | None) -> str:
    candidate = (encoding or "utf-8").strip() or "utf-8"
    try:
        codecs.lookup(candidate)
    except LookupError:
        candidate = "utf-8"
    return raw_bytes.decode(candidate, errors="replace")


async def _read_streamed_body_bounded(
    resp: httpx.Response,
    max_response_bytes: int,
) -> str:
    effective_cap = min(_MAX_RESPONSE_BYTES, max(1, max_response_bytes))
    chunk_budget = LoopBudget(max_steps=effective_cap + 64)
    chunks: list[bytes] = []
    collected = 0
    async for chunk in resp.aiter_bytes():
        chunk_budget.tick()
        if not chunk:
            continue
        remaining = effective_cap - collected
        if len(chunk) >= remaining:
            chunks.append(chunk[:remaining])
            break
        chunks.append(chunk)
        collected += len(chunk)
    return _decode_bounded_body(b"".join(chunks), resp.encoding)


async def _send_single_streamed_hop(
    client: httpx.AsyncClient,
    url: httpx.URL,
    *,
    user_agent: str,
    clamped_timeout: int,
    max_response_bytes: int,
) -> tuple[str | None, str, str]:
    req = client.build_request(
        "GET",
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "text/html, text/plain;q=0.9, */*;q=0.5",
        },
        timeout=float(clamped_timeout),
    )
    async with asyncio.timeout(float(clamped_timeout)):
        resp = await client.send(req, stream=True, follow_redirects=False)
        try:
            if resp.status_code in _REDIRECT_STATUS_CODES:
                return resp.headers.get("location", "").strip(), "", ""
            resp.raise_for_status()
            ct_header = resp.headers.get("content-type", "text/plain")
            body_text = await _read_streamed_body_bounded(resp, max_response_bytes)
            return None, body_text, ct_header
        finally:
            await resp.aclose()


async def _send_validated_get(
    client: httpx.AsyncClient,
    initial_url: httpx.URL,
    *,
    user_agent: str,
    clamped_timeout: int,
    require_resolvable_dns: bool,
    max_response_bytes: int = _MAX_RESPONSE_BYTES,
) -> tuple[httpx.URL, str, str]:
    current_url = initial_url
    hop_budget = LoopBudget(max_steps=_MAX_REDIRECT_HOPS + 1)
    hops_followed = 0
    while hops_followed <= _MAX_REDIRECT_HOPS:
        hop_budget.tick()
        redirect_loc, body_text, ct_header = await _send_single_streamed_hop(
            client,
            current_url,
            user_agent=user_agent,
            clamped_timeout=clamped_timeout,
            max_response_bytes=max_response_bytes,
        )
        if redirect_loc is None:
            return current_url, body_text, ct_header
        if not redirect_loc:
            msg = f"Redirect from '{current_url}' omitted Location header."
            raise ValueError(msg)
        if hops_followed >= _MAX_REDIRECT_HOPS:
            msg = f"Exceeded maximum redirect hops ({_MAX_REDIRECT_HOPS}) from '{initial_url}'."
            raise ValueError(msg)
        hops_followed += 1
        resolved_next = str(current_url.join(redirect_loc))
        current_url = await _validate_http_target_url(
            resolved_next,
            require_resolvable_dns=require_resolvable_dns,
        )
    msg = f"Exceeded maximum redirect hops ({_MAX_REDIRECT_HOPS}) from '{initial_url}'."
    raise ValueError(msg)


async def _fetch_via_client(
    client: httpx.AsyncClient,
    target_url: httpx.URL,
    user_agent: str,
    clamped_timeout: int,
    *,
    require_resolvable_dns: bool,
    max_response_bytes: int = _MAX_RESPONSE_BYTES,
) -> FetchedDocument:
    final_url, body_text, ct_header = await _send_validated_get(
        client,
        target_url,
        user_agent=user_agent,
        clamped_timeout=clamped_timeout,
        require_resolvable_dns=require_resolvable_dns,
        max_response_bytes=max_response_bytes,
    )
    title, text_body, norm_media = _normalize_fetched_body(body_text, ct_header, str(final_url))
    return FetchedDocument(
        url=str(final_url),
        title=title,
        content_text=text_body,
        media_type=norm_media,
    )


def _extract_attr_match(pattern: re.Pattern[str], attrs_str: str) -> str:
    found = pattern.search(attrs_str)
    if found is None:
        return ""
    for group_val in found.groups():
        if group_val is not None:
            return group_val
    return ""


def _extract_ddg_candidates(raw_html: str) -> list[tuple[str, str, str]]:
    anchors = list(_ANCHOR_ELEMENT_RE.finditer(raw_html))
    primary: list[tuple[str, str, str]] = []
    fallback: list[tuple[str, str, str]] = []
    for idx, anchor in enumerate(anchors):
        attrs_str = anchor.group(1)
        href = _extract_attr_match(_HREF_ATTR_RE, attrs_str)
        if not href:
            continue
        classes = set(_extract_attr_match(_CLASS_ATTR_RE, attrs_str).split())
        title = _clean_html_fragment(anchor.group(2))
        if bool(classes & {"result__a", "result-link"}):
            next_pos = anchors[idx + 1].start() if idx + 1 < len(anchors) else len(raw_html)
            win_end = min(len(raw_html), max(next_pos + 1024, anchor.end() + 2048))
            snip_window = raw_html[anchor.end() : win_end]
            snip_match = _SNIPPET_ELEMENT_RE.search(snip_window)
            snippet = _clean_html_fragment(snip_match.group(1)) if snip_match is not None else ""
            primary.append((href, title, snippet))
        else:
            fallback.append((href, title, ""))
    return primary if primary else fallback


def _unwrap_duckduckgo_href(raw_href: str) -> str | None:
    href = html.unescape(raw_href).strip()
    if not href:
        return None
    if href.startswith("//"):
        href = f"https:{href}"
    elif href.startswith("/"):
        href = f"https://html.duckduckgo.com{href}"
    parsed = urllib.parse.urlsplit(href)
    if parsed.query:
        uddg_vals = urllib.parse.parse_qs(parsed.query).get("uddg")
        if uddg_vals and uddg_vals[0].strip():
            return uddg_vals[0].strip()
    host = (parsed.hostname or "").lower()
    if host == "duckduckgo.com" or host.endswith(".duckduckgo.com"):
        return None
    return href


async def _extract_direct_query_items(
    query: SearchQuery,
    *,
    require_resolvable_dns: bool,
) -> tuple[SearchResultItem, ...]:
    seen_urls: set[str] = set()
    items: list[SearchResultItem] = []
    for raw_match in _DIRECT_URL_RE.findall(query.query_text):
        trimmed = raw_match.rstrip(".,;:!?")
        try:
            validated = await _validate_http_target_url(
                trimmed,
                require_resolvable_dns=require_resolvable_dns,
            )
        except ValueError:
            continue
        url_str = str(validated)
        if url_str in seen_urls:
            continue
        seen_urls.add(url_str)
        items.append(
            SearchResultItem(
                url=url_str,
                title=url_str[:512],
                snippet=f"Direct URL extracted from query: {query.query_text[:256]}",
            )
        )
        if len(items) >= query.max_results:
            break
    return tuple(items)


async def _parse_duckduckgo_html_results(
    raw_html: str,
    max_results: int,
    *,
    require_resolvable_dns: bool,
) -> tuple[SearchResultItem, ...]:
    seen_urls: set[str] = set()
    items: list[SearchResultItem] = []
    for raw_href, raw_title, raw_snippet in _extract_ddg_candidates(raw_html):
        unwrapped = _unwrap_duckduckgo_href(raw_href)
        if unwrapped is None:
            continue
        try:
            validated = await _validate_http_target_url(
                unwrapped,
                require_resolvable_dns=require_resolvable_dns,
            )
        except ValueError:
            continue
        url_str = str(validated)
        if url_str in seen_urls:
            continue
        seen_urls.add(url_str)
        clean_title = (raw_title.strip() or url_str)[:512]
        clean_snippet = raw_snippet.strip()[:4_000]
        items.append(SearchResultItem(url=url_str, title=clean_title, snippet=clean_snippet))
        if len(items) >= max_results:
            break
    return tuple(items)


async def _discover_via_duckduckgo_html(
    client: httpx.AsyncClient,
    query: SearchQuery,
    *,
    user_agent: str,
    clamped_timeout: int,
    require_resolvable_dns: bool,
    max_response_bytes: int = _MAX_RESPONSE_BYTES,
) -> tuple[SearchResultItem, ...]:
    ddg_base = await _validate_http_target_url(
        _DDG_HTML_LITE_ENDPOINT,
        require_resolvable_dns=require_resolvable_dns,
    )
    ddg_url = ddg_base.copy_merge_params({"q": query.query_text})
    _final_url, body_text, _ct_header = await _send_validated_get(
        client,
        ddg_url,
        user_agent=user_agent,
        clamped_timeout=clamped_timeout,
        require_resolvable_dns=require_resolvable_dns,
        max_response_bytes=max_response_bytes,
    )
    return await _parse_duckduckgo_html_results(
        body_text,
        query.max_results,
        require_resolvable_dns=require_resolvable_dns,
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
        max_response_bytes: BoundedResponseBytes = _MAX_RESPONSE_BYTES,
    ) -> None:
        self._search_backend: SearchBackendFn | None = search_backend
        self._http_client: httpx.AsyncClient | None = http_client
        self._default_timeout_sec: int = clamp_http_timeout_sec(default_timeout_sec)
        self._user_agent: str = user_agent
        self._max_response_bytes: int = min(_MAX_RESPONSE_BYTES, max(1_024, max_response_bytes))

    @jezz_callable
    async def search(self, query: SearchQuery) -> tuple[SearchResultItem, ...]:
        """Execute bounded discovery via custom backend, direct URLs, or DuckDuckGo HTML Lite."""
        effective_timeout = clamp_http_timeout_sec(query.timeout_sec or self._default_timeout_sec)
        async with asyncio.timeout(float(effective_timeout)):
            if self._search_backend is not None:
                raw_items = await self._search_backend(query)
                return tuple(raw_items)[: query.max_results]

            require_dns = self._http_client is None
            direct_items = await _extract_direct_query_items(
                query,
                require_resolvable_dns=require_dns,
            )
            if direct_items:
                return direct_items
            if self._http_client is not None:
                return await _discover_via_duckduckgo_html(
                    self._http_client,
                    query,
                    user_agent=self._user_agent,
                    clamped_timeout=effective_timeout,
                    require_resolvable_dns=False,
                    max_response_bytes=self._max_response_bytes,
                )
            async with httpx.AsyncClient(
                timeout=float(effective_timeout),
                follow_redirects=False,
            ) as owned_client:
                return await _discover_via_duckduckgo_html(
                    owned_client,
                    query,
                    user_agent=self._user_agent,
                    clamped_timeout=effective_timeout,
                    require_resolvable_dns=True,
                    max_response_bytes=self._max_response_bytes,
                )

    @jezz_callable
    async def fetch(
        self,
        url: ShortText,
        *,
        timeout_sec: BoundedHttpTimeoutSec = 15,
    ) -> FetchedDocument:
        """Fetch and sanitize ``url`` within [1, 30]s across <= 5 SSRF-validated redirect hops."""
        clamped = clamp_http_timeout_sec(timeout_sec or self._default_timeout_sec)
        require_dns = self._http_client is None
        async with asyncio.timeout(float(clamped)):
            target_url = await _validate_http_target_url(url, require_resolvable_dns=require_dns)
            if self._http_client is not None:
                return await _fetch_via_client(
                    self._http_client,
                    target_url,
                    self._user_agent,
                    clamped,
                    require_resolvable_dns=False,
                    max_response_bytes=self._max_response_bytes,
                )
            async with httpx.AsyncClient(
                timeout=float(clamped),
                follow_redirects=False,
            ) as owned_client:
                return await _fetch_via_client(
                    owned_client,
                    target_url,
                    self._user_agent,
                    clamped,
                    require_resolvable_dns=True,
                    max_response_bytes=self._max_response_bytes,
                )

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
