"""Verification suite for General Research Kernel, SearchProviderPort, and Falsification Lens."""

import asyncio
import os
import socket
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Final

import httpx
import pytest
from bedrock.domain import (
    IndexedPassage,
    ProvenanceSpan,
    compute_sha256_hex,
    parse_credential_vault_uri,
)
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.agents.agy_model import AntigravityCliModel
from jezz.guards import BudgetExceededError, ContainedPath
from jezz.secrets import EnvVarSecretProvider
from pydantic_ai.capabilities import WebFetch, WebSearch
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from augur.domain import (
    ClaimDisposition,
    FetchedDocument,
    SearchProviderPort,
    SearchQuery,
    SearchResultItem,
    SynthesizedClaim,
)
from augur.kernel import (
    HybridWebSearchAdapter,
    ResearchRunConfig,
    resolve_runtime_research_model,
    run_epistemic_research,
    verify_dossier_claims,
)

_DOC_ALPHA_BODY: Final[str] = (
    "<html><head><title>Capacities Architecture</title></head><body>"
    "<p>Content-addressed provenance prevents unverified epistemic drift.</p></body></html>"
)
_DOC_BETA_BODY: Final[str] = (
    "Cross-family claim falsification eliminates single-vendor blind spots."
)
_DDG_LITE_HTML: Final[str] = (
    "<html><body>"
    '<div class="result">'
    '<a rel="nofollow" class="result__a" '
    'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.example.org%2Fprovenance&amp;rut=1">'
    "Provenance <b>Architecture</b></a>"
    '<a class="result__snippet" href="#">Content-addressed <b>SHA-256</b> spans.</a>'
    "</div>"
    '<div class="result">'
    '<a class="result__a" href="http://127.0.0.1:8080/internal">Poisoned Loopback Hit</a>'
    '<div class="result__snippet">Should be pruned by SSRF filter.</div>'
    "</div>"
    '<div class="result">'
    '<a class="result__a" href="https://docs.example.org/falsification">'
    "Cross-Family Falsification</a>"
    '<div class="result__snippet">Independent vendor family audit.</div>'
    "</div>"
    "</body></html>"
)
_BLOCKED_SSRF_URLS: Final[tuple[str, ...]] = (
    "http://localhost/admin",
    "http://api.localhost:8080/v1",
    "http://printer.local/status",
    "http://metadata.google.internal/computeMetadata/v1/",
    "http://127.0.0.1/secret",
    "http://[::1]/secret",
    "http://[::ffff:127.0.0.1]/secret",
    "http://10.0.0.1/internal",
    "http://172.16.5.4/internal",
    "http://192.168.1.1/router",
    "http://[fc00::1]/ula",
    "http://169.254.169.254/latest/meta-data/",
    "http://[fe80::1]/link-local",
    "http://224.0.0.1/multicast",
    "http://0.0.0.0/unspec",
    "http://240.0.0.1/reserved",
    "http://2130706433/decimal-loopback",
    "http://0x7f000001/hex-loopback",
    "http://0177.0.0.1/octal-loopback",
    "http://127.1/short-loopback",
)


class _TrackedOversizedStream(httpx.AsyncByteStream):
    """Chunked AsyncByteStream tracking yielded bytes and aclose() disposition (INV-017)."""

    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks = chunks
        self.bytes_yielded = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            self.bytes_yielded += len(chunk)
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def _build_search_and_http_fixture() -> tuple[HybridWebSearchAdapter, httpx.AsyncClient]:
    async def _search_backend(query: SearchQuery) -> tuple[SearchResultItem, ...]:
        items = (
            SearchResultItem(
                url="https://docs.example.org/provenance",
                title="Provenance Architecture",
                snippet="Content-addressed provenance overview.",
            ),
            SearchResultItem(
                url="https://docs.example.org/falsification",
                title="Cross-Family Falsification",
                snippet="Independent vendor family audit.",
            ),
        )
        return items[: query.max_results]

    def _http_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "html.duckduckgo.com" and request.url.path == "/html/":
            return httpx.Response(
                200,
                text=_DDG_LITE_HTML,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        if request.url.path == "/provenance":
            return httpx.Response(
                200,
                text=_DOC_ALPHA_BODY,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        if request.url.path == "/falsification":
            return httpx.Response(
                200,
                text=_DOC_BETA_BODY,
                headers={"content-type": "text/plain; charset=utf-8"},
            )
        return httpx.Response(404, text="not found")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_http_handler))
    adapter = HybridWebSearchAdapter(
        search_backend=_search_backend,
        http_client=client,
        default_timeout_sec=12,
    )
    return adapter, client


def _make_structured_output_call(info: AgentInfo, payload: dict[str, object]) -> ModelResponse:
    tool_name = info.output_tools[0].name
    return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=payload)])


async def test_research_orchestrator_provenance_and_falsification(tmp_path: Path) -> None:
    """Archives sources to lake + index prior to synthesis and seals cross-family dossier."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "research_lake"))
    index = LanceHybridIndex(
        ContainedPath.from_parts(tmp_path, "research_lance"),
        artifact_lake=lake,
    )
    search_adapter, http_client = _build_search_and_http_fixture()
    assert isinstance(search_adapter, SearchProviderPort)
    saw_pre_synthesis_index = False

    def _synth_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal saw_pre_synthesis_index
        hits = index.search_hybrid("augur_test_ns", "provenance falsification", top_k=5)
        assert len(hits) == 2
        saw_pre_synthesis_index = True
        first_span = hits[0].passage.provenance
        second_span = hits[1].passage.provenance
        return _make_structured_output_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-RES-01",
                        "statement": "Content-addressed provenance prevents epistemic drift.",
                        "confidence": 0.94,
                        "provenance_spans": [
                            {
                                "artifact_uri": first_span.artifact_uri,
                                "artifact_sha256": first_span.artifact_sha256,
                                "start_byte": 0,
                                "end_byte": min(24, first_span.end_byte),
                            }
                        ],
                    },
                    {
                        "claim_id": "CLM-RES-02",
                        "statement": "Cross-family review catches single-family blind spots.",
                        "confidence": 0.91,
                        "provenance_spans": [
                            {
                                "artifact_uri": second_span.artifact_uri,
                                "artifact_sha256": second_span.artifact_sha256,
                                "start_byte": 0,
                                "end_byte": min(24, second_span.end_byte),
                            }
                        ],
                    },
                ]
            },
        )

    def _falsifier_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _make_structured_output_call(
            info,
            {
                "outcome": "supported",
                "rationale": "Verified directly against archived CAS byte slice.",
                "contradicting_spans": [],
            },
        )

    cfg = ResearchRunConfig(
        dossier_id="DOS-RES-01",
        query="provenance and cross-family falsification",
        synthesizer_model="antigravity:gemini-3.8-pro",
        falsifier_model="anthropic:claude-sonnet-4-6",
        corpus_namespace="augur_test_ns",
        max_sources=2,
        max_audit_steps=8,
    )
    async with http_client:
        dossier = await run_epistemic_research(
            cfg,
            search_provider=search_adapter,
            artifact_lake=lake,
            hybrid_index=index,
            synthesizer_runtime_model=FunctionModel(_synth_fn),
            falsifier_runtime_model=FunctionModel(_falsifier_fn),
        )

    assert saw_pre_synthesis_index is True
    assert dossier.synthesizer_family == "google"
    assert dossier.falsifier_family == "anthropic"
    assert len(dossier.archived_artifacts) == 2
    assert len(dossier.claims) == 2
    assert all(v.passed for v in dossier.verdicts)


async def test_research_orchestrator_fails_closed_on_invalid_provenance_span(
    tmp_path: Path,
) -> None:
    """Sealing fails closed if synthesizer cites out-of-range byte offsets (INV-008)."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "bad_span_lake"))
    index = LanceHybridIndex(
        ContainedPath.from_parts(tmp_path, "bad_span_lance"),
        artifact_lake=lake,
    )
    search_adapter, http_client = _build_search_and_http_fixture()

    def _bad_synth_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        hits = index.search_hybrid("bad_ns", "provenance", top_k=2)
        span = hits[0].passage.provenance
        return _make_structured_output_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-BAD-01",
                        "statement": "Hallucinated byte offset beyond blob ceiling.",
                        "confidence": 0.5,
                        "provenance_spans": [
                            {
                                "artifact_uri": span.artifact_uri,
                                "artifact_sha256": span.artifact_sha256,
                                "start_byte": 0,
                                "end_byte": span.end_byte + 500,
                            }
                        ],
                    }
                ]
            },
        )

    def _unused_falsifier(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _make_structured_output_call(
            info,
            {"outcome": "supported", "rationale": "ok", "contradicting_spans": []},
        )

    cfg = ResearchRunConfig(
        dossier_id="DOS-BAD-01",
        query="provenance",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="openai:gpt-5.5",
        corpus_namespace="bad_ns",
        max_sources=1,
    )
    async with http_client:
        with pytest.raises(ValueError, match="exceeds"):
            await run_epistemic_research(
                cfg,
                search_provider=search_adapter,
                artifact_lake=lake,
                hybrid_index=index,
                synthesizer_runtime_model=FunctionModel(_bad_synth_fn),
                falsifier_runtime_model=FunctionModel(_unused_falsifier),
            )


async def test_falsifier_enforces_distinct_family_and_loop_budget() -> None:
    """verify_dossier_claims rejects matching vendor families and enforces LoopBudget (INV-009)."""
    with pytest.raises(ValueError, match="distinct"):
        ResearchRunConfig(
            dossier_id="DOS-SAME",
            query="invalid same family",
            synthesizer_model="antigravity:gemini-3.8-pro",
            falsifier_model="google:gemini-3.8-flash",
        )

    raw = b"Verified source passage bytes."
    sha = compute_sha256_hex(raw)
    uri = f"cas://sha256/{sha}"
    span = ProvenanceSpan(artifact_uri=uri, artifact_sha256=sha, start_byte=0, end_byte=len(raw))
    passage = IndexedPassage(
        passage_id="psg-1",
        corpus_namespace="ns",
        text=raw.decode("utf-8"),
        provenance=span,
    )
    claims = (
        SynthesizedClaim(claim_id="c1", statement="Claim one.", provenance_spans=(span,)),
        SynthesizedClaim(claim_id="c2", statement="Claim two.", provenance_spans=(span,)),
    )

    def _reviewer_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _make_structured_output_call(
            info,
            {"outcome": ClaimDisposition.CONTESTED.value, "rationale": "Needs narrower scope."},
        )

    with pytest.raises(ValueError, match="distinct model families"):
        await verify_dossier_claims(
            claims,
            (passage,),
            synthesizer_model="antigravity:gemini-3.8-pro",
            reviewer_model="google:gemini-3.8-flash",
            reviewer_runtime_model=FunctionModel(_reviewer_fn),
        )

    with pytest.raises(BudgetExceededError):
        await verify_dossier_claims(
            claims,
            (passage,),
            synthesizer_model="google:gemini-3.8-flash",
            reviewer_model="anthropic:claude-sonnet-4-6",
            reviewer_runtime_model=FunctionModel(_reviewer_fn),
            max_audit_steps=1,
        )


def _build_redirect_test_transport(dispatched_urls: list[str]) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        dispatched_urls.append(str(request.url))
        path = request.url.path
        if path == "/hop-1":
            return httpx.Response(302, headers={"location": "/hop-2"})
        if path == "/hop-2":
            return httpx.Response(
                301,
                headers={"location": "https://public.verified.example/provenance"},
            )
        if path == "/provenance":
            return httpx.Response(200, text=_DOC_ALPHA_BODY, headers={"content-type": "text/html"})
        if path == "/redirect-ssrf":
            return httpx.Response(
                302,
                headers={"location": "http://169.254.169.254/latest/meta-data/"},
            )
        if path.startswith("/loop-"):
            idx = int(path.removeprefix("/loop-"))
            return httpx.Response(302, headers={"location": f"/loop-{idx + 1}"})
        return httpx.Response(404, text="not found")

    return httpx.MockTransport(_handler)


async def test_search_ssrf_and_redirect_hop_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rejects non-global IP literals, DNS rebinding, SSRF redirects, and >5 redirect hops."""
    dispatched_urls: list[str] = []

    def _fake_getaddrinfo(
        host: str,
        port: object,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]]:
        _ = (family, type, proto, flags)
        port_num = port if isinstance(port, int) else 443
        if host == "rebind.attacker.example":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    6,
                    "",
                    ("169.254.169.254", port_num),
                )
            ]
        if host == "public.verified.example":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    6,
                    "",
                    ("93.184.215.14", port_num),
                )
            ]
        raise socket.gaierror(-2, f"unmapped host {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    uninjected = HybridWebSearchAdapter()
    with pytest.raises(ValueError):
        await uninjected.fetch("https://rebind.attacker.example/secret")
    with pytest.raises(ValueError, match="DNS"):
        await uninjected.fetch("https://unmapped.nonexistent.example/doc")

    async with httpx.AsyncClient(
        transport=_build_redirect_test_transport(dispatched_urls),
    ) as client:
        adapter = HybridWebSearchAdapter(http_client=client)
        for bad_url in _BLOCKED_SSRF_URLS:
            with pytest.raises(ValueError):
                await adapter.fetch(bad_url)
        with pytest.raises(ValueError):
            await adapter.fetch("https://rebind.attacker.example/secret")
        assert dispatched_urls == []

        followed = await adapter.fetch("https://public.verified.example/hop-1")
        assert followed.url == "https://public.verified.example/provenance"
        assert "Content-addressed provenance" in followed.content_text

        with pytest.raises(ValueError):
            await adapter.fetch("https://public.verified.example/redirect-ssrf")
        assert not any("169.254.169.254" in seen for seen in dispatched_urls)

        with pytest.raises(ValueError, match="redirect"):
            await adapter.fetch("https://public.verified.example/loop-0")


async def test_async_dns_timeout_and_bounded_stream_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async loop DNS runs inside timeout and streamed bodies cap at 524_288 bytes (INV-017)."""
    head_prefix = b"<html><head><title>Bounded Stream</title></head><body>"
    first_chunk = head_prefix + (b"A" * (65_536 - len(head_prefix)))
    oversized_stream = _TrackedOversizedStream((first_chunk, *(b"B" * 65_536 for _ in range(19))))
    split_utf8_body = b"x" * 524_287 + "€".encode()
    split_stream = _TrackedOversizedStream((split_utf8_body,))
    err_stream = _TrackedOversizedStream((b"upstream failure",))

    def _stream_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oversized":
            return httpx.Response(
                200,
                stream=oversized_stream,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        if request.url.path == "/split-utf8":
            return httpx.Response(
                200,
                stream=split_stream,
                headers={"content-type": "text/plain; charset=bogus-charset"},
            )
        return httpx.Response(503, stream=err_stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_stream_handler)) as client:
        adapter = HybridWebSearchAdapter(http_client=client)
        doc = await adapter.fetch("https://docs.example.org/oversized")
        assert doc.title == "Bounded Stream"
        assert oversized_stream.bytes_yielded == 524_288
        assert oversized_stream.closed is True

        split_doc = await adapter.fetch("https://docs.example.org/split-utf8")
        assert len(split_doc.content_text) == 60_000
        assert split_stream.closed is True

        with pytest.raises(httpx.HTTPStatusError):
            await adapter.fetch("https://docs.example.org/error")
        assert err_stream.closed is True

    loop = asyncio.get_running_loop()
    recorded_dns: list[tuple[object, object, int]] = []

    async def _slow_loop_getaddrinfo(
        host: object,
        port: object,
        *,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[tuple[socket.AddressFamily, socket.SocketKind, int, str, tuple[str, int]]]:
        _ = (family, proto, flags)
        recorded_dns.append((host, port, type))
        if host == "slow-dns.verified.example":
            await asyncio.sleep(5.0)
        port_num = port if isinstance(port, int) else 443
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.215.14", port_num))]

    monkeypatch.setattr(loop, "getaddrinfo", _slow_loop_getaddrinfo)
    uninjected = HybridWebSearchAdapter(default_timeout_sec=1)
    direct_hits = await uninjected.search(
        SearchQuery(query_text="Check https://fast-dns.verified.example/doc", timeout_sec=1)
    )
    assert len(direct_hits) == 1
    assert ("fast-dns.verified.example", 443, socket.SOCK_STREAM) in recorded_dns

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        await uninjected.fetch("https://slow-dns.verified.example/doc", timeout_sec=1)
    assert (time.monotonic() - started) < 2.0


async def test_default_html_discovery_backend_and_orchestrator(tmp_path: Path) -> None:
    """Default search_backend=None discovers direct query URLs and DuckDuckGo HTML Lite hits."""
    _, http_client = _build_search_and_http_fixture()
    default_adapter = HybridWebSearchAdapter(http_client=http_client)
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "ddg_lake"))
    index = LanceHybridIndex(
        ContainedPath.from_parts(tmp_path, "ddg_lance"),
        artifact_lake=lake,
    )

    def _synth_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        hits = index.search_hybrid("ddg_ns", "provenance", top_k=5)
        span = hits[0].passage.provenance
        return _make_structured_output_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-DDG-01",
                        "statement": "Built-in HTML discovery archives verified public sources.",
                        "confidence": 0.93,
                        "provenance_spans": [
                            {
                                "artifact_uri": span.artifact_uri,
                                "artifact_sha256": span.artifact_sha256,
                                "start_byte": 0,
                                "end_byte": min(20, span.end_byte),
                            }
                        ],
                    }
                ]
            },
        )

    def _falsifier_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _make_structured_output_call(
            info,
            {"outcome": "supported", "rationale": "Corroborated.", "contradicting_spans": []},
        )

    async with http_client:
        direct_hits = await default_adapter.search(
            SearchQuery(
                query_text="Audit https://docs.example.org/provenance and http://127.0.0.1/skip",
                max_results=5,
            )
        )
        assert [h.url for h in direct_hits] == ["https://docs.example.org/provenance"]

        ddg_hits = await default_adapter.search(
            SearchQuery(query_text="provenance architecture", max_results=5)
        )
        assert [h.url for h in ddg_hits] == [
            "https://docs.example.org/provenance",
            "https://docs.example.org/falsification",
        ]
        assert ddg_hits[0].title == "Provenance Architecture"
        assert "SHA-256" in ddg_hits[0].snippet

        dossier = await run_epistemic_research(
            ResearchRunConfig(
                dossier_id="DOS-DDG-01",
                query="provenance architecture",
                synthesizer_model="google:gemini-3.8-flash",
                falsifier_model="anthropic:claude-sonnet-4-6",
                corpus_namespace="ddg_ns",
                max_sources=2,
            ),
            search_provider=default_adapter,
            artifact_lake=lake,
            hybrid_index=index,
            synthesizer_runtime_model=FunctionModel(_synth_fn),
            falsifier_runtime_model=FunctionModel(_falsifier_fn),
        )
    assert len(dossier.archived_artifacts) == 2
    assert dossier.claims[0].claim_id == "CLM-DDG-01"


@settings(deadline=None, max_examples=12)
@given(raw_timeout=st.integers(min_value=1, max_value=30))
async def test_provider_resolution_and_web_capabilities(raw_timeout: int) -> None:
    """Model resolver avoids os.environ mutation; HybridWebSearchAdapter builds capabilities."""
    before_env = dict(os.environ)
    agy_model = resolve_runtime_research_model("antigravity:claude-opus-4-6")
    assert isinstance(agy_model, AntigravityCliModel)

    secret_prov = EnvVarSecretProvider(environ={"AUGUR_TEST_ANTHROPIC_KEY": "sk-ant-test-key"})
    direct_model = resolve_runtime_research_model(
        "anthropic:claude-sonnet-4-6",
        credential_ref=parse_credential_vault_uri("env://AUGUR_TEST_ANTHROPIC_KEY"),
        secret_provider=secret_prov,
    )
    assert direct_model.model_name == "claude-sonnet-4-6"
    assert dict(os.environ) == before_env

    _, mock_client = _build_search_and_http_fixture()
    default_adapter = HybridWebSearchAdapter(http_client=mock_client)
    with pytest.raises(ValueError, match="http/https"):
        await default_adapter.fetch("ftp://invalid.example.org/file")

    adapter, client = _build_search_and_http_fixture()
    web_search_cap, web_fetch_cap = adapter.build_agent_capabilities(prefer_native=False)
    assert isinstance(web_search_cap, WebSearch)
    assert isinstance(web_fetch_cap, WebFetch)
    async with client, mock_client:
        discovered = await default_adapter.search(SearchQuery(query_text="provenance"))
        assert len(discovered) == 2
        doc: FetchedDocument = await adapter.fetch(
            "https://docs.example.org/provenance",
            timeout_sec=raw_timeout,
        )
    assert doc.title == "Capacities Architecture"
    assert "<html>" not in doc.content_text
    assert "Content-addressed provenance" in doc.content_text
