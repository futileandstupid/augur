"""Hexagonal port protocols for dual-plane connectors, search, citations, and vertex blocking."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Protocol, runtime_checkable

from alloy.domain import ValidatedCoreEnvelope
from bedrock.domain import (
    ArtifactLakePort,
    ArtifactWriteReceipt,
    BoundedSearchTopK,
    EmbeddingVectorTuple,
    GraphVertexRecord,
    GraphVertexSearchHit,
    HybridIndexPort,
    IndexedPassage,
    OptionalShortText,
)
from jezz.guards import FiniteFloat, IdentifierStr, NonNegativeInt, ShortText
from pydantic import Field

from augur.domain.bounds import BoundedHttpTimeoutSec
from augur.domain.citations import BoundedCitationHopDepth, ExternalCitationRef
from augur.domain.schemas import (
    BoundConnectorCapability,
    ConnectorCapabilitySpec,
    FetchedDocument,
    SearchQuery,
    SearchResultItem,
)

type BoundedIngestBatchLimit = Annotated[int, Field(ge=1, le=500)]
type CitationVerificationOutput = tuple[
    tuple[ExternalCitationRef, ...],
    tuple[ArtifactWriteReceipt, ...],
    tuple[IndexedPassage, ...],
]


@runtime_checkable
class ConnectorPort(Protocol):
    """Dual-Plane capability connector port (Plane A alloy ingest + Plane B Monty/MCP tools)."""

    @property
    def connector_id(self) -> IdentifierStr:
        """Stable identifier naming this connector namespace."""
        ...

    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        """Return JSON-serializable Plane B capability descriptors with posture ranks."""
        ...

    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        """Return runtime-bound Plane B callables encapsulating host vault resolution."""
        ...

    async def ingest_batch(
        self,
        *,
        limit: BoundedIngestBatchLimit = 50,
    ) -> tuple[ValidatedCoreEnvelope, ...]:
        """Execute Plane A batch normalization into sealed ``ValidatedCoreEnvelope`` records."""
        ...


@runtime_checkable
class SearchProviderPort(Protocol):
    """Pluggable web and corpus search/fetch port feeding ``bedrock`` archival."""

    async def search(self, query: SearchQuery) -> tuple[SearchResultItem, ...]:
        """Execute bounded query discovery and return candidate URLs with snippets."""
        ...

    async def fetch(
        self,
        url: ShortText,
        *,
        timeout_sec: BoundedHttpTimeoutSec = 15,
    ) -> FetchedDocument:
        """Fetch and normalize document text for content-addressed archival."""
        ...


@runtime_checkable
class UpstreamCitationVerifierPort(Protocol):
    """READ_ONLY bibliographic and primary-text citation verification port (INV-CITE-004)."""

    async def verify_citations(
        self,
        citations: tuple[ExternalCitationRef, ...],
        artifact_lake: ArtifactLakePort,
        hybrid_index: HybridIndexPort,
        *,
        max_hop_depth: BoundedCitationHopDepth = 1,
    ) -> CitationVerificationOutput:
        """Resolve upstream citations within <= 1 hop and archive primary or abstract blobs."""
        ...


@runtime_checkable
class VertexBlockingIndexPort(Protocol):
    """Hybrid BM25 + vector vertex candidate blocking port satisfied by ``LanceHybridIndex``."""

    def upsert_graph_vertices(
        self,
        vertices: Annotated[Sequence[GraphVertexRecord], Field(max_length=1000)],
        *,
        embeddings: (
            Annotated[Mapping[IdentifierStr, EmbeddingVectorTuple], Field(max_length=1000)] | None
        ) = None,
    ) -> NonNegativeInt:
        """Upsert ``GraphVertexRecord`` entries for cross-document hybrid blocking."""
        ...

    def search_graph_vertices(
        self,
        graph_namespace: IdentifierStr,
        query_text: ShortText,
        *,
        node_kind: OptionalShortText = "",
        query_embedding: EmbeddingVectorTuple = (),
        top_k: BoundedSearchTopK = 10,
        lexical_weight: FiniteFloat = 0.5,
    ) -> tuple[GraphVertexSearchHit, ...]:
        """Retrieve top-K candidate ``GraphVertexSearchHit`` matches ordered by ``fused_score``."""
        ...
