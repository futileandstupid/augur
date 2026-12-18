"""Verification suite for General Research Kernel, SearchProviderPort, and Falsification Lens."""

import asyncio
import os
import socket
import tempfile
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Final

import httpx
import pytest
from bedrock.domain import (
    EmbeddingVectorTuple,
    HybridSearchHit,
    IndexedPassage,
    ProvenanceSpan,
    compute_sha256_hex,
    parse_credential_vault_uri,
)
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.agents.agy_model import AgyTurnResult, AntigravityCliModel
from jezz.guards import BudgetExceededError, ContainedPath
from jezz.secrets import EnvVarSecretProvider
from pydantic_ai.capabilities import WebFetch, WebSearch
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    UserPromptPart,
)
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


def _extract_user_prompt_text(messages: list[ModelMessage]) -> str:
    return "\n".join(
        str(part.content)
        for msg in messages
        if isinstance(msg, ModelRequest)
        for part in msg.parts
        if isinstance(part, UserPromptPart)
    )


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


async def test_falsifier_audit_prompt_preserves_deep_provenance_spans_beyond_4000_bytes() -> None:
    """_format_audit_prompt includes exact UTF-8 cited spans even past byte 4000 (INV-019)."""
    prefix = ("SQLite WAL overview section. " * 210).encode("utf-8")
    deep_witness = (
        "SQLite 3.11.0 large-transaction WAL commit ≥ 100 MiB — witness WAL_311_DEEP_€."
    ).encode()
    suffix = (" Appendix checkpoint metrics." * 140).encode("utf-8")
    full_blob = prefix + deep_witness + suffix
    assert len(prefix) >= 5_200
    sha = compute_sha256_hex(full_blob)
    uri = f"cas://sha256/{sha}"

    deep_span = ProvenanceSpan(
        artifact_uri=uri,
        artifact_sha256=sha,
        start_byte=len(prefix),
        end_byte=len(prefix) + len(deep_witness),
    )
    monolithic = IndexedPassage(
        passage_id="wal-mono",
        corpus_namespace="wal_ns",
        text=full_blob.decode("utf-8"),
        provenance=ProvenanceSpan(
            artifact_uri=uri,
            artifact_sha256=sha,
            start_byte=0,
            end_byte=len(full_blob),
        ),
    )
    claim = SynthesizedClaim(
        claim_id="wal-large-tx",
        statement="SQLite 3.11.0 improved large WAL transactions.",
        provenance_spans=(deep_span,),
    )
    expected_excerpt = deep_witness.decode("utf-8")

    def _strict_reviewer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_txt = _extract_user_prompt_text(messages)
        outcome = "supported" if expected_excerpt in prompt_txt else "refuted"
        return _make_structured_output_call(
            info,
            {"outcome": outcome, "rationale": "Checked exact span bytes."},
        )

    verdicts = await verify_dossier_claims(
        (claim,),
        (monolithic,),
        synthesizer_model="antigravity:claude-sonnet-4-6",
        reviewer_model="google:gemini-3.8-flash",
        reviewer_runtime_model=FunctionModel(_strict_reviewer),
        agent_timeout_sec=120,
    )
    assert verdicts[0].outcome == ClaimDisposition.SUPPORTED

    split_pt = len(prefix) + 24
    chunk_a = IndexedPassage(
        passage_id="wal-c0",
        corpus_namespace="wal_ns",
        text=full_blob[:split_pt].decode("utf-8"),
        provenance=ProvenanceSpan(
            artifact_uri=uri,
            artifact_sha256=sha,
            start_byte=0,
            end_byte=split_pt,
        ),
    )
    chunk_b = IndexedPassage(
        passage_id="wal-c1",
        corpus_namespace="wal_ns",
        text=full_blob[split_pt:].decode("utf-8"),
        provenance=ProvenanceSpan(
            artifact_uri=uri,
            artifact_sha256=sha,
            start_byte=split_pt,
            end_byte=len(full_blob),
        ),
    )
    straddle_verdicts = await verify_dossier_claims(
        (claim,),
        (chunk_a, chunk_b),
        synthesizer_model="antigravity:claude-sonnet-4-6",
        reviewer_model="google:gemini-3.8-flash",
        reviewer_runtime_model=FunctionModel(_strict_reviewer),
    )
    assert straddle_verdicts[0].outcome == ClaimDisposition.SUPPORTED


def _build_deep_html_rfc_fixture() -> tuple[HybridWebSearchAdapter, httpx.AsyncClient]:
    deep_html = (
        "<html><head><title>RFC 8785 JCS Specification</title>"
        "<STYLE type='text/css'>body { content: 'CSS_POLLUTION_MARKER'; }</STYLE>"
        "<script src='/head.js' />"
        "<ScRiPt type='text/javascript'>\nconst leak = 'JS_POLLUTION_MARKER';\n</script >"
        "</head><body>"
        + ("<p>Boilerplate table of contents and introduction entry.</p>" * 160)
        + "<section>Section 3.2.2.3: IEEE 754 -0.0 serializes as 0 and NaN is rejected "
        "(RFC8785_DEEP_SECTION_WITNESS).</section>"
        + ("<p>Trailing normative appendix notes.</p>" * 60)
        + "<script>window.__UNCLOSED_TAIL__ = 'TAIL_JS_POLLUTION';"
    )

    async def _search_fn(_q: SearchQuery) -> tuple[SearchResultItem, ...]:
        return (
            SearchResultItem(
                url="https://docs.example.org/rfc8785",
                title="RFC 8785 JCS",
                snippet="JSON Canonicalization Scheme.",
            ),
        )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/rfc8785":
            return httpx.Response(
                200,
                text=deep_html,
                headers={"content-type": "text/html; charset=utf-8"},
            )
        return httpx.Response(404, text="missing")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    adapter = HybridWebSearchAdapter(search_backend=_search_fn, http_client=client)
    return adapter, client


async def test_html_script_style_stripping_and_deep_document_utf8_chunk_archival(
    tmp_path: Path,
) -> None:
    """Strips script/style blocks and chunks >6 KB docs for deep hybrid retrieval (INV-020)."""
    adapter, client = _build_deep_html_rfc_fixture()
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "chunk_lake"))
    index = LanceHybridIndex(
        ContainedPath.from_parts(tmp_path, "chunk_lance"),
        artifact_lake=lake,
    )

    def _synth_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_txt = _extract_user_prompt_text(messages)
        assert "RFC8785_DEEP_SECTION_WITNESS" in prompt_txt
        hits = index.search_hybrid("rfc_ns", "IEEE 754 -0.0 NaN RFC8785_DEEP_SECTION_WITNESS")
        assert len(hits) >= 2
        top_span = hits[0].passage.provenance
        assert top_span.start_byte >= 6_000
        return _make_structured_output_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-RFC-DEEP",
                        "statement": "IEEE 754 -0.0 serializes as 0 and NaN is rejected.",
                        "confidence": 0.97,
                        "provenance_spans": [
                            {
                                "artifact_uri": top_span.artifact_uri,
                                "artifact_sha256": top_span.artifact_sha256,
                                "start_byte": top_span.start_byte,
                                "end_byte": top_span.end_byte,
                            }
                        ],
                    }
                ]
            },
        )

    def _falsifier_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_txt = _extract_user_prompt_text(messages)
        outcome = "supported" if "RFC8785_DEEP_SECTION_WITNESS" in prompt_txt else "refuted"
        return _make_structured_output_call(
            info,
            {"outcome": outcome, "rationale": "Deep span present in audit prompt."},
        )

    async with client:
        fetched = await adapter.fetch("https://docs.example.org/rfc8785")
        assert "CSS_POLLUTION_MARKER" not in fetched.content_text
        assert "JS_POLLUTION_MARKER" not in fetched.content_text
        assert "TAIL_JS_POLLUTION" not in fetched.content_text
        assert "RFC8785_DEEP_SECTION_WITNESS" in fetched.content_text

        dossier = await run_epistemic_research(
            ResearchRunConfig(
                dossier_id="DOS-RFC-8785",
                query="IEEE 754 -0.0 NaN RFC8785_DEEP_SECTION_WITNESS",
                synthesizer_model="google:gemini-3.8-flash",
                falsifier_model="anthropic:claude-sonnet-4-6",
                corpus_namespace="rfc_ns",
                max_sources=1,
            ),
            search_provider=adapter,
            artifact_lake=lake,
            hybrid_index=index,
            synthesizer_runtime_model=FunctionModel(_synth_fn),
            falsifier_runtime_model=FunctionModel(_falsifier_fn),
        )
    assert len(dossier.archived_artifacts) == 1
    assert dossier.verdicts[0].outcome == ClaimDisposition.SUPPORTED


@settings(deadline=None, max_examples=10)
@given(
    segment=st.text(
        alphabet=st.sampled_from(("a", " ", "\n", "é", "Ω", "€", "漢", "🧪", "𐍈")),
        min_size=120,
        max_size=260,
    )
)
async def test_utf8_chunk_archival_exact_byte_partition_property(segment: str) -> None:
    """Multi-byte UTF-8 documents partition into contiguous valid byte spans (INV-020, INV-019)."""
    doc_body = (segment + " ") * 45 + "DEEP_PROP_TARGET_Ω€🧪"
    ns = "prop_ns"

    async def _search_fn(_q: SearchQuery) -> tuple[SearchResultItem, ...]:
        return (SearchResultItem(url="https://docs.example.org/u", title="U", snippet="u"),)

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=doc_body))
    )
    adapter = HybridWebSearchAdapter(search_backend=_search_fn, http_client=client)

    with tempfile.TemporaryDirectory() as raw_dir:
        tmp_root = Path(raw_dir).resolve()
        lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_root, "lake"))
        index = LanceHybridIndex(
            ContainedPath.from_parts(tmp_root, "index"),
            artifact_lake=lake,
        )

        def _synth_fn(_m: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            all_hits = index.search_hybrid(ns, "DEEP_PROP_TARGET_Ω€🧪", top_k=50)
            ordered = sorted(all_hits, key=lambda h: h.passage.provenance.start_byte)
            raw_expected = doc_body.strip().encode("utf-8")
            assert ordered[0].passage.provenance.start_byte == 0
            assert ordered[-1].passage.provenance.end_byte == len(raw_expected)
            reconstructed = b"".join(h.passage.text.encode("utf-8") for h in ordered)
            assert reconstructed == raw_expected
            sp = all_hits[0].passage.provenance
            return _make_structured_output_call(
                info,
                {
                    "claims": [
                        {
                            "claim_id": "CLM-UTF8",
                            "statement": "UTF-8 chunks reconstruct exact parent artifact bytes.",
                            "provenance_spans": [
                                {
                                    "artifact_uri": sp.artifact_uri,
                                    "artifact_sha256": sp.artifact_sha256,
                                    "start_byte": sp.start_byte,
                                    "end_byte": sp.end_byte,
                                }
                            ],
                        }
                    ]
                },
            )

        def _falsifier_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            txt = _extract_user_prompt_text(messages)
            ok = "DEEP_PROP_TARGET_Ω€🧪" in txt
            return _make_structured_output_call(
                info,
                {"outcome": "supported" if ok else "refuted", "rationale": "UTF-8 verified."},
            )

        async with client:
            dossier = await run_epistemic_research(
                ResearchRunConfig(
                    dossier_id="DOS-UTF8",
                    query="DEEP_PROP_TARGET_Ω€🧪",
                    synthesizer_model="google:gemini-3.8-flash",
                    falsifier_model="anthropic:claude-sonnet-4-6",
                    corpus_namespace=ns,
                    max_sources=1,
                ),
                search_provider=adapter,
                artifact_lake=lake,
                hybrid_index=index,
                synthesizer_runtime_model=FunctionModel(_synth_fn),
                falsifier_runtime_model=FunctionModel(_falsifier_fn),
            )
        assert dossier.verdicts[0].outcome == ClaimDisposition.SUPPORTED


class _FaultyBackfillSearchProvider:
    """Cohesive SearchProviderPort double simulating 403, timeout, SSRF, and empty hits."""

    def __init__(self, *, succeed_urls: frozenset[str], empty_err: Exception) -> None:
        self._succeed_urls = succeed_urls
        self._empty_err = empty_err
        self.requested_max_results: list[int] = []

    async def search(self, query: SearchQuery) -> tuple[SearchResultItem, ...]:
        self.requested_max_results.append(query.max_results)
        urls = (
            "https://stackoverflow.example/q/403-forbidden",
            "https://slow.example/read-timeout",
            "https://bad.example/ssrf-value-error",
            "https://empty.example/blank-body",
            "https://sqlite.example/wal-doc-1",
            "https://sqlite.example/wal-doc-2",
        )
        tag = f"targets={len(self._succeed_urls)} err={type(self._empty_err).__name__}"
        return tuple(
            SearchResultItem(url=u, title=f"Hit {i}", snippet=tag)
            for i, u in enumerate(urls[: query.max_results])
        )

    async def fetch(self, url: str, *, timeout_sec: int = 15) -> FetchedDocument:
        _ = (timeout_sec, len(self.requested_max_results))
        if "403-forbidden" in url:
            req = httpx.Request("GET", url)
            resp = httpx.Response(403, request=req)
            raise httpx.HTTPStatusError("403 Forbidden", request=req, response=resp)
        if "read-timeout" in url:
            raise self._empty_err
        if "ssrf-value-error" in url:
            msg = "Blocked redirect hop"
            raise ValueError(msg)
        if "blank-body" in url:
            return FetchedDocument(url=url, title="Blank", content_text="   \n  ")
        if url in self._succeed_urls:
            return FetchedDocument(
                url=url,
                title="SQLite WAL Documentation",
                content_text=f"Concurrent readers with single writer ({url}).",
            )
        raise httpx.ConnectTimeout("upstream connect timeout")


async def test_decoupled_agent_turn_timeout_and_search_candidate_backfill(
    tmp_path: Path,
) -> None:
    """agent_timeout_sec decouples LLM turns from HTTP; 4xx/timeouts backfill (INV-021/022)."""
    provider = _FaultyBackfillSearchProvider(
        succeed_urls=frozenset(
            {"https://sqlite.example/wal-doc-1", "https://sqlite.example/wal-doc-2"}
        ),
        empty_err=TimeoutError(),
    )
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "bf_lake"))
    index = LanceHybridIndex(ContainedPath.from_parts(tmp_path, "bf_lance"), artifact_lake=lake)

    async def _slow_synth(_m: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await asyncio.sleep(1.15)
        hits = index.search_hybrid("bf_ns", "concurrent readers", top_k=2)
        sp = hits[0].passage.provenance
        return _make_structured_output_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-BF-01",
                        "statement": "WAL supports concurrent readers during single writer.",
                        "provenance_spans": [
                            {
                                "artifact_uri": sp.artifact_uri,
                                "artifact_sha256": sp.artifact_sha256,
                                "start_byte": sp.start_byte,
                                "end_byte": min(sp.start_byte + 20, sp.end_byte),
                            }
                        ],
                    }
                ]
            },
        )

    async def _slow_reviewer(_m: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await asyncio.sleep(0.2)
        return _make_structured_output_call(
            info,
            {"outcome": "supported", "rationale": "Backfilled primary docs verified."},
        )

    cfg = ResearchRunConfig(
        dossier_id="DOS-BF-01",
        query="sqlite wal concurrent readers single writer",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        corpus_namespace="bf_ns",
        max_sources=2,
        timeout_sec=1,
        agent_timeout_sec=5,
    )
    dossier = await run_epistemic_research(
        cfg,
        search_provider=provider,
        artifact_lake=lake,
        hybrid_index=index,
        synthesizer_runtime_model=FunctionModel(_slow_synth),
        falsifier_runtime_model=FunctionModel(_slow_reviewer),
    )
    assert provider.requested_max_results == [6]
    assert len(dossier.archived_artifacts) == 2

    all_fail_provider = _FaultyBackfillSearchProvider(
        succeed_urls=frozenset(),
        empty_err=TimeoutError(),
    )
    with pytest.raises(ValueError, match="candidate"):
        await run_epistemic_research(
            cfg,
            search_provider=all_fail_provider,
            artifact_lake=lake,
            hybrid_index=index,
            synthesizer_runtime_model=FunctionModel(_slow_synth),
            falsifier_runtime_model=FunctionModel(_slow_reviewer),
        )


def _build_adversarial_backfill_adapter(
    fetched_paths: list[str],
) -> tuple[HybridWebSearchAdapter, httpx.AsyncClient]:
    wal_html = (
        "<html><head><title>WAL Spec</title>"
        '<script data-pat="a/>">const s = "QUOTED_ATTR_JS_LEAK";</script></head><body>'
        '<!-- <script src="legacy.js"> --><!-- a > b -->'
        "<p>When frame < max_frame and size > 0, WAL_ADVERSARIAL_WITNESS holds.</p>"
        "</body></html>"
    )

    async def _search_fn(query: SearchQuery) -> tuple[SearchResultItem, ...]:
        urls = (
            "https://empty.example.org/blank-200",
            "https://spa.example.org/js-only",
            "https://docs.example.org/wal",
            "https://docs.example.org/wal",
            "http://docs.example.org/wal",
            "https://docs.example.org/checkpoint",
        )
        return tuple(
            SearchResultItem(url=u, title=f"Cand {i}", snippet="wal")
            for i, u in enumerate(urls[: query.max_results])
        )

    def _handler(request: httpx.Request) -> httpx.Response:
        fetched_paths.append(f"{request.url.scheme}://{request.url.host}{request.url.path}")
        if request.url.host == "empty.example.org":
            return httpx.Response(200, text="   \n\t  ", headers={"content-type": "text/plain"})
        if request.url.host == "spa.example.org":
            return httpx.Response(
                200,
                text="<html><body><script>mountSpa()</script><style>.x{}</style></body></html>",
                headers={"content-type": "text/html"},
            )
        if request.url.scheme == "http" and request.url.path == "/wal":
            return httpx.Response(301, headers={"location": "https://docs.example.org/wal"})
        if request.url.path == "/wal":
            return httpx.Response(200, text=wal_html, headers={"content-type": "text/html"})
        return httpx.Response(
            200,
            text="Checkpoint starvation prevention witness (CHECKPOINT_DOC_2).",
            headers={"content-type": "text/plain"},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    return HybridWebSearchAdapter(search_backend=_search_fn, http_client=client), client


async def test_http_empty_body_backfill_url_dedup_and_adversarial_html(tmp_path: Path) -> None:
    """Real HTTP empty/JS shells skip, redirects dedup, and HTML comments sanitize (INV-020/022)."""
    fetched_paths: list[str] = []
    adapter, client = _build_adversarial_backfill_adapter(fetched_paths)
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "adv_lake"))
    index = LanceHybridIndex(ContainedPath.from_parts(tmp_path, "adv_lance"), artifact_lake=lake)

    def _synth_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_txt = _extract_user_prompt_text(messages)
        assert "WAL_ADVERSARIAL_WITNESS" in prompt_txt
        assert "When frame < max_frame and size > 0" in prompt_txt
        assert "QUOTED_ATTR_JS_LEAK" not in prompt_txt
        assert "b -->" not in prompt_txt
        assert "empty.example.org" not in prompt_txt
        assert "spa.example.org" not in prompt_txt
        assert "CHECKPOINT_DOC_2" in prompt_txt
        hits = index.search_hybrid("adv_ns", "WAL_ADVERSARIAL_WITNESS", top_k=4)
        sp = hits[0].passage.provenance
        return _make_structured_output_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-ADV-01",
                        "statement": "WAL checkpoint inequalities and HTML comment sanitization.",
                        "provenance_spans": [
                            {
                                "artifact_uri": sp.artifact_uri,
                                "artifact_sha256": sp.artifact_sha256,
                                "start_byte": sp.start_byte,
                                "end_byte": sp.end_byte,
                            }
                        ],
                    }
                ]
            },
        )

    def _rev_fn(_m: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _make_structured_output_call(info, {"outcome": "supported", "rationale": "ok"})

    async with client:
        blank_doc = await adapter.fetch("https://empty.example.org/blank-200")
        spa_doc = await adapter.fetch("https://spa.example.org/js-only")
        assert blank_doc.content_text == ""
        assert spa_doc.content_text == ""
        fetched_paths.clear()
        dossier = await run_epistemic_research(
            ResearchRunConfig(
                dossier_id="DOS-ADV-01",
                query="WAL_ADVERSARIAL_WITNESS",
                synthesizer_model="google:gemini-3.8-flash",
                falsifier_model="anthropic:claude-sonnet-4-6",
                corpus_namespace="adv_ns",
                max_sources=2,
            ),
            search_provider=adapter,
            artifact_lake=lake,
            hybrid_index=index,
            synthesizer_runtime_model=FunctionModel(_synth_fn),
            falsifier_runtime_model=FunctionModel(_rev_fn),
        )
    assert len(dossier.archived_artifacts) == 2
    assert fetched_paths.count("https://docs.example.org/wal") == 2
    assert fetched_paths.count("http://docs.example.org/wal") == 1


async def test_sequential_runs_isolate_shared_hybrid_namespace_and_dense_chunks(
    tmp_path: Path,
) -> None:
    """Second run in shared corpus_namespace excludes prior-run URIs and preserves dense chunks."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "shared_lake"))
    index = LanceHybridIndex(
        ContainedPath.from_parts(tmp_path, "shared_lance"),
        artifact_lake=lake,
    )
    run1_body = ("sqlite wal concurrent readers " * 40).strip()
    run2_body = ("漢" * 48_000) + " " + ("x" * 6_400) + " sqlite DENSE_TAIL_WITNESS_6600"

    def _make_single_doc_adapter(body: str) -> tuple[HybridWebSearchAdapter, httpx.AsyncClient]:
        async def _s(_q: SearchQuery) -> tuple[SearchResultItem, ...]:
            return (SearchResultItem(url="https://docs.example.org/doc", title="D", snippet="d"),)

        cli = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=body))
        )
        return HybridWebSearchAdapter(search_backend=_s, http_client=cli), cli

    def _rev_fn(_m: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return _make_structured_output_call(info, {"outcome": "supported", "rationale": "ok"})

    ad1, cli1 = _make_single_doc_adapter(run1_body)
    async with cli1:
        d1 = await run_epistemic_research(
            ResearchRunConfig(
                dossier_id="DOS-A1",
                query="sqlite wal concurrent readers",
                synthesizer_model="google:gemini-3.8-flash",
                falsifier_model="anthropic:claude-sonnet-4-6",
                max_sources=1,
            ),
            search_provider=ad1,
            artifact_lake=lake,
            hybrid_index=index,
            synthesizer_runtime_model=FunctionModel(
                lambda _m, info: _make_structured_output_call(
                    info,
                    {
                        "claims": [
                            {
                                "claim_id": "CLM-R1",
                                "statement": "Run 1 statement.",
                                "provenance_spans": [
                                    {
                                        "artifact_uri": (
                                            f"cas://sha256/{compute_sha256_hex(run1_body.encode())}"
                                        ),
                                        "artifact_sha256": compute_sha256_hex(run1_body.encode()),
                                        "start_byte": 0,
                                        "end_byte": 24,
                                    }
                                ],
                            }
                        ]
                    },
                )
            ),
            falsifier_runtime_model=FunctionModel(_rev_fn),
        )
    run1_uri = d1.archived_artifacts[0].artifact_uri

    def _run2_synth(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_txt = _extract_user_prompt_text(messages)
        assert run1_uri not in prompt_txt
        assert "DENSE_TAIL_WITNESS_6600" in prompt_txt
        raw2 = run2_body.encode("utf-8")
        sha2 = compute_sha256_hex(raw2)
        return _make_structured_output_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-R2",
                        "statement": "Run 2 isolated statement.",
                        "provenance_spans": [
                            {
                                "artifact_uri": f"cas://sha256/{sha2}",
                                "artifact_sha256": sha2,
                                "start_byte": len(raw2) - 24,
                                "end_byte": len(raw2),
                            }
                        ],
                    }
                ]
            },
        )

    ad2, cli2 = _make_single_doc_adapter(run2_body)
    async with cli2:
        d2 = await run_epistemic_research(
            ResearchRunConfig(
                dossier_id="DOS-Z2",
                query="sqlite wal concurrent readers",
                synthesizer_model="google:gemini-3.8-flash",
                falsifier_model="anthropic:claude-sonnet-4-6",
                max_sources=1,
            ),
            search_provider=ad2,
            artifact_lake=lake,
            hybrid_index=index,
            synthesizer_runtime_model=FunctionModel(_run2_synth),
            falsifier_runtime_model=FunctionModel(_rev_fn),
        )
    assert d2.archived_artifacts[0].artifact_uri != run1_uri


class _RecordingAgyRunner:
    """AntigravityRunnerPort test double recording forwarded timeout_sec deadlines."""

    def __init__(self) -> None:
        self.recorded_timeouts: list[float] = []

    async def run_turn(
        self,
        agy_model: str,
        prompt: str,
        *,
        conversation_id: str | None = None,
        timeout_sec: float = 240.0,
    ) -> AgyTurnResult:
        _ = (agy_model, prompt, conversation_id)
        self.recorded_timeouts.append(timeout_sec)
        return AgyTurnResult(
            conversation_id="conv-1",
            response_text='{"outcome": "supported", "rationale": "ok"}',
            input_tokens=10,
            output_tokens=5,
        )


async def test_agy_timeout_forwarding_and_sha_isolated_falsification_segments() -> None:
    """Forwards 300s timeout to AntigravityCliModel and isolates digests in audit prompts."""
    runner = _RecordingAgyRunner()
    resolved = resolve_runtime_research_model(
        "antigravity:claude-opus-4-6",
        agy_runner=runner,
        timeout_sec=300,
    )
    assert isinstance(resolved, AntigravityCliModel)

    v1_raw = b"Spec v1 normative text."
    v2_raw = b"Spec v1 normative text. STALE_V2_TAIL_CONTAMINATION"
    sha1 = compute_sha256_hex(v1_raw)
    sha2 = compute_sha256_hex(v2_raw)
    shared_uri = "https://docs.example.org/spec"
    p_v1 = IndexedPassage(
        passage_id="p-v1",
        corpus_namespace="ns",
        text=v1_raw.decode("utf-8"),
        provenance=ProvenanceSpan(
            artifact_uri=shared_uri,
            artifact_sha256=sha1,
            start_byte=0,
            end_byte=len(v1_raw),
        ),
    )
    p_v2 = IndexedPassage(
        passage_id="p-v2",
        corpus_namespace="ns",
        text=v2_raw.decode("utf-8"),
        provenance=ProvenanceSpan(
            artifact_uri=shared_uri,
            artifact_sha256=sha2,
            start_byte=0,
            end_byte=len(v2_raw),
        ),
    )
    claim = SynthesizedClaim(
        claim_id="CLM-SHA-ISO",
        statement="Spec v1 normative claim.",
        provenance_spans=(p_v1.provenance,),
    )

    def _check_prompt(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_txt = _extract_user_prompt_text(messages)
        leaked = "STALE_V2_TAIL_CONTAMINATION" in prompt_txt
        return _make_structured_output_call(
            info,
            {"outcome": "refuted" if leaked else "supported", "rationale": "Checked digest."},
        )

    verdicts = await verify_dossier_claims(
        (claim,),
        (p_v1, p_v2),
        synthesizer_model="google:gemini-3.8-flash",
        reviewer_model="anthropic:claude-sonnet-4-6",
        reviewer_runtime_model=FunctionModel(_check_prompt),
    )
    assert verdicts[0].outcome == ClaimDisposition.SUPPORTED
    agy_verdicts = await verify_dossier_claims(
        (claim,),
        (p_v1,),
        synthesizer_model="google:gemini-3.8-flash",
        reviewer_model="antigravity:claude-opus-4-6",
        reviewer_runtime_model=resolved,
        agent_timeout_sec=300,
    )
    assert agy_verdicts[0].outcome == ClaimDisposition.SUPPORTED
    assert runner.recorded_timeouts == [300.0]

    unindexed_span = ProvenanceSpan(
        artifact_uri=f"cas://sha256/{'f' * 64}",
        artifact_sha256="f" * 64,
        start_byte=0,
        end_byte=10,
    )
    fallback_claim = SynthesizedClaim(
        claim_id="CLM-FALLBACK",
        statement="Claim against unindexed span exercises fallback prompt lines.",
        provenance_spans=(unindexed_span,),
    )
    fb_verdicts = await verify_dossier_claims(
        (fallback_claim,),
        (p_v1,),
        synthesizer_model="google:gemini-3.8-flash",
        reviewer_model="anthropic:claude-sonnet-4-6",
        reviewer_runtime_model=FunctionModel(_check_prompt),
    )
    assert fb_verdicts[0].outcome == ClaimDisposition.SUPPORTED


@settings(deadline=None, max_examples=15)
@given(
    js_var=st.from_regex(r"[A-Za-z]{4,12}", fullmatch=True),
    body_word=st.from_regex(r"[A-Za-z]{5,14}", fullmatch=True),
)
async def test_all_empty_http_200_fail_closed_and_html_comment_script_property(
    js_var: str,
    body_word: str,
) -> None:
    """All-empty HTTP 200 responses fail closed; comments/quoted attrs never drop body text."""
    html_doc = (
        f'<html><body><!-- <script src="old.js"> --><!-- x > y -->'
        f'<script data-close="x/>">const {js_var} = "LEAK_TOKEN_99";</script>'
        f"<p>Alpha < Beta and Gamma > Delta {body_word}</p></body></html>"
    )

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/prop":
            return httpx.Response(200, text=html_doc, headers={"content-type": "text/html"})
        return httpx.Response(200, text="<html><body><script>noop()</script></body></html>")

    async def _empty_search(_q: SearchQuery) -> tuple[SearchResultItem, ...]:
        return (
            SearchResultItem(url="https://docs.example.org/e1", title="E1", snippet="e"),
            SearchResultItem(url="https://docs.example.org/e2", title="E2", snippet="e"),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as cli:
        adapter = HybridWebSearchAdapter(search_backend=_empty_search, http_client=cli)
        prop_doc = await adapter.fetch("https://docs.example.org/prop")
        assert body_word in prop_doc.content_text
        assert "Alpha < Beta and Gamma > Delta" in prop_doc.content_text
        assert "LEAK_TOKEN_99" not in prop_doc.content_text
        with tempfile.TemporaryDirectory() as raw_dir:
            root = Path(raw_dir).resolve()
            lake = LocalCasArtifactLake(ContainedPath.from_parts(root, "lk"))
            idx = LanceHybridIndex(ContainedPath.from_parts(root, "ix"), artifact_lake=lake)
            noop_model = FunctionModel(
                lambda _m, info: _make_structured_output_call(
                    info,
                    {"outcome": "supported", "rationale": "ok"},
                )
            )
            with pytest.raises(ValueError, match="non-empty"):
                await run_epistemic_research(
                    ResearchRunConfig(
                        dossier_id="DOS-EMPTY-200",
                        query="empty check",
                        synthesizer_model="google:gemini-3.8-flash",
                        falsifier_model="anthropic:claude-sonnet-4-6",
                        max_sources=1,
                    ),
                    search_provider=adapter,
                    artifact_lake=lake,
                    hybrid_index=idx,
                    synthesizer_runtime_model=noop_model,
                    falsifier_runtime_model=noop_model,
                )


class _StaleWindowHybridIndex:
    """HybridIndexPort double simulating a saturated index returning stale/colliding hits."""

    def __init__(self) -> None:
        self._upserted: list[IndexedPassage] = []

    def upsert_passages(self, passages: Sequence[IndexedPassage]) -> int:
        self._upserted.extend(passages)
        return len(passages)

    def search_hybrid(
        self,
        corpus_namespace: str,
        query_text: str,
        *,
        query_embedding: EmbeddingVectorTuple = (),
        top_k: int = 10,
        lexical_weight: float = 0.5,
    ) -> tuple[HybridSearchHit, ...]:
        _ = (corpus_namespace, query_text, query_embedding, top_k, lexical_weight)
        if not self._upserted:
            return ()
        stale_prov = ProvenanceSpan(
            artifact_uri=f"cas://sha256/{'e' * 64}",
            artifact_sha256="e" * 64,
            start_byte=0,
            end_byte=12,
        )
        colliding = IndexedPassage(
            passage_id=self._upserted[0].passage_id,
            corpus_namespace=self._upserted[0].corpus_namespace,
            text="stale collision",
            provenance=stale_prov,
        )
        return (
            HybridSearchHit(
                passage=colliding,
                lexical_score=1.0,
                vector_score=0.0,
                fused_score=1.0,
            ),
        )


async def test_synthesis_lexical_backfill_when_hybrid_index_returns_stale_hits(
    tmp_path: Path,
) -> None:
    """Lexical fallback ranks current-run passages if search_hybrid yields only stale hits."""
    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "stale_lake"))
    stale_index = _StaleWindowHybridIndex()
    doc_text = ("Header boilerplate.\n\n" * 240) + "Deep lexical match BACKFILL_DEEP_TOKEN."
    cli = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=doc_text))
    )

    async def _search_fn(_q: SearchQuery) -> tuple[SearchResultItem, ...]:
        return (SearchResultItem(url="https://docs.example.org/deep", title="D", snippet="d"),)

    adapter = HybridWebSearchAdapter(search_backend=_search_fn, http_client=cli)
    raw = doc_text.strip().encode("utf-8")
    sha = compute_sha256_hex(raw)

    def _synth_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt_txt = _extract_user_prompt_text(messages)
        assert "BACKFILL_DEEP_TOKEN" in prompt_txt
        assert ("e" * 64) not in prompt_txt
        return _make_structured_output_call(
            info,
            {
                "claims": [
                    {
                        "claim_id": "CLM-LEX-BF",
                        "statement": "Lexical backfill ranked deep chunk.",
                        "provenance_spans": [
                            {
                                "artifact_uri": f"cas://sha256/{sha}",
                                "artifact_sha256": sha,
                                "start_byte": len(raw) - 24,
                                "end_byte": len(raw),
                            }
                        ],
                    }
                ]
            },
        )

    rev_model = FunctionModel(
        lambda _m, info: _make_structured_output_call(
            info,
            {"outcome": "supported", "rationale": "ok"},
        )
    )
    async with cli:
        dossier = await run_epistemic_research(
            ResearchRunConfig(
                dossier_id="DOS-STALE-IX",
                query="BACKFILL_DEEP_TOKEN",
                synthesizer_model="google:gemini-3.8-flash",
                falsifier_model="anthropic:claude-sonnet-4-6",
                max_sources=1,
            ),
            search_provider=adapter,
            artifact_lake=lake,
            hybrid_index=stale_index,
            synthesizer_runtime_model=FunctionModel(_synth_fn),
            falsifier_runtime_model=rev_model,
        )
    assert dossier.claims[0].claim_id == "CLM-LEX-BF"
