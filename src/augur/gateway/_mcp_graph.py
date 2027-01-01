"""Stdio MCP tools for document compilation, outline, and correlation."""

from pathlib import Path
from typing import Annotated, Final

import httpx
from bedrock.domain import CasConflictError, Sha256HexStr
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    ContainedPath,
    IdentifierStr,
    InstanceGuard,
    NonNegativeInt,
    PositiveInt,
    ShortText,
    jezz_callable,
    read_bounded_text,
)
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, ValidationError

from augur.compiler import (
    BoundedBlockingTopK,
    ClusterAdjudicatorPort,
    CorpusCorrelationReport,
    CorpusCorrelatorConfig,
    DeterministicRuleClusterAdjudicator,
    DeterministicRuleWindowExtractor,
    WindowExtractionPort,
    compile_and_persist_document,
    correlate_corpus_graphs,
)
from augur.domain import (
    ArtifactSourceClass,
    VertexBlockingIndexPort,
    render_document_outline,
)
from augur.gateway.bedrock_runtime import BedrockPortOverrides, resolve_bedrock_runtime_ports

type GuardedMcpServerObj = Annotated[MCPServer[object], InstanceGuard(MCPServer)]
type DocShaTuple = Annotated[
    tuple[Sha256HexStr, ...],
    WIRE_TUPLE_VALIDATOR,
    Field(min_length=1, max_length=256),
]

_GRAPH_MCP_ERRORS: Final[tuple[type[BaseException], ...]] = (
    CasConflictError,
    FileNotFoundError,
    ValidationError,
    ValueError,
    TypeError,
    RuntimeError,
    OSError,
    httpx.HTTPError,
)
_GRAPH_READ_ANNOTATIONS: Final[ToolAnnotations] = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


class McpCompileDocumentReport(BaseModel):
    """Structured MCP report returned by ``augur_compile_document``."""

    model_config = STRICT_FROZEN_CONFIG

    graph_namespace: IdentifierStr
    doc_sha256: Sha256HexStr
    artifact_uri: ShortText
    subgraph_artifact_uri: ShortText
    node_count: PositiveInt
    edge_count: NonNegativeInt
    outline: BoundedText


class McpOutlineReport(BaseModel):
    """Structured MCP report returned by ``augur_render_outline``."""

    model_config = STRICT_FROZEN_CONFIG

    graph_namespace: IdentifierStr
    doc_sha256: Sha256HexStr
    outline: BoundedText


class GraphMcpPortBundle(BaseModel):
    """Optional graph/compiler overrides threaded from ``AugurMcpDependencies``."""

    model_config = STRICT_FROZEN_CONFIG

    overrides: BedrockPortOverrides = BedrockPortOverrides()
    window_extractor: (
        Annotated[WindowExtractionPort, InstanceGuard(WindowExtractionPort)] | None
    ) = None
    cluster_adjudicator: (
        Annotated[ClusterAdjudicatorPort, InstanceGuard(ClusterAdjudicatorPort)] | None
    ) = None


def _fmt_graph_tool_err(exc: BaseException) -> str:
    cls_name = type(exc).__name__
    msg = str(exc).strip()
    return f"{cls_name}: {msg}" if msg else cls_name


def _resolve_mcp_doc_bytes(
    anchor: Path,
    content_text: str,
    input_path: str | None,
    title_hint: str,
) -> tuple[bytes, str]:
    if input_path is not None and input_path.strip():
        cleaned = input_path.strip()
        if ".." in Path(cleaned).parts:
            msg = f"Parent-directory traversal ('..') prohibited in input_path '{cleaned}'."
            raise ValueError(msg)
        in_cp = ContainedPath.from_parts(anchor, cleaned)
        raw = read_bounded_text(in_cp).encode("utf-8")
        hint = title_hint if title_hint != "Document Root" else in_cp.resolved_path.name[:200]
        return raw, hint
    if content_text.strip():
        return content_text.encode("utf-8"), title_hint
    msg = "augur_compile_document requires non-empty content_text or input_path."
    raise ValueError(msg)


async def _execute_mcp_compile_doc(
    anchor: Path,
    bundle: GraphMcpPortBundle,
    bedrock_manifest: str | None,
    doc_args: tuple[str, str | None, str, str | None, str],
) -> McpCompileDocumentReport:
    content_text, input_path, graph_namespace, artifact_class, title_hint = doc_args
    try:
        raw_bytes, eff_title = _resolve_mcp_doc_bytes(anchor, content_text, input_path, title_hint)
        ports = resolve_bedrock_runtime_ports(
            anchor,
            manifest_path=bedrock_manifest,
            overrides=bundle.overrides,
        )
        extractor: WindowExtractionPort = (
            bundle.window_extractor
            if bundle.window_extractor is not None
            else DeterministicRuleWindowExtractor()
        )
        blocking = (
            ports.hybrid_index if isinstance(ports.hybrid_index, VertexBlockingIndexPort) else None
        )
        art_cls = ArtifactSourceClass(artifact_class) if artifact_class is not None else None
        compiled, sub_rec = await compile_and_persist_document(
            raw_bytes,
            graph_namespace=graph_namespace,
            artifact_lake=ports.artifact_lake,
            state_store=ports.state_store,
            corpus_graph=ports.corpus_graph,
            blocking_index=blocking,
            extractor=extractor,
            artifact_class=art_cls,
            title_hint=eff_title,
        )
        doc_uri = compiled.nodes[0].provenance_spans[0].artifact_uri
        return McpCompileDocumentReport(
            graph_namespace=compiled.graph_namespace,
            doc_sha256=compiled.doc_sha256,
            artifact_uri=doc_uri,
            subgraph_artifact_uri=sub_rec.artifact_uri,
            node_count=len(compiled.nodes),
            edge_count=len(compiled.edges),
            outline=render_document_outline(compiled),
        )
    except _GRAPH_MCP_ERRORS as exc:
        raise ToolError(_fmt_graph_tool_err(exc)) from exc


def _execute_mcp_render_outline(
    anchor: Path,
    bundle: GraphMcpPortBundle,
    bedrock_manifest: str | None,
    doc_sha256: str,
    graph_namespace: str,
) -> McpOutlineReport:
    try:
        ports = resolve_bedrock_runtime_ports(
            anchor,
            manifest_path=bedrock_manifest,
            overrides=bundle.overrides,
        )
        stored = ports.corpus_graph.get_document_subgraph(graph_namespace, doc_sha256)
        if stored is None:
            msg = f"Document subgraph '{doc_sha256}' not found in '{graph_namespace}'."
            raise ValueError(msg)
        return McpOutlineReport(
            graph_namespace=graph_namespace,
            doc_sha256=doc_sha256,
            outline=render_document_outline(stored),
        )
    except _GRAPH_MCP_ERRORS as exc:
        raise ToolError(_fmt_graph_tool_err(exc)) from exc


async def _execute_mcp_correlate(
    anchor: Path,
    bundle: GraphMcpPortBundle,
    bedrock_manifest: str | None,
    doc_sha256s: DocShaTuple,
    cfg: CorpusCorrelatorConfig,
) -> CorpusCorrelationReport:
    try:
        ports = resolve_bedrock_runtime_ports(
            anchor,
            manifest_path=bedrock_manifest,
            overrides=bundle.overrides,
        )
        adjudicator: ClusterAdjudicatorPort = (
            bundle.cluster_adjudicator
            if bundle.cluster_adjudicator is not None
            else DeterministicRuleClusterAdjudicator()
        )
        blocking = (
            ports.hybrid_index if isinstance(ports.hybrid_index, VertexBlockingIndexPort) else None
        )
        return await correlate_corpus_graphs(
            cfg,
            doc_sha256s=doc_sha256s,
            corpus_graph=ports.corpus_graph,
            blocking_index=blocking,
            adjudicator=adjudicator,
        )
    except _GRAPH_MCP_ERRORS as exc:
        raise ToolError(_fmt_graph_tool_err(exc)) from exc


@jezz_callable
def register_graph_mcp_tools(
    server: GuardedMcpServerObj,
    *,
    anchor: Path,
    bundle: GraphMcpPortBundle,
    bedrock_manifest: ShortText | None = None,
) -> None:
    """Register compile, outline, and correlate tools onto ``server``."""

    async def _compile_doc_tool(
        content_text: BoundedText = "",
        input_path: ShortText | None = None,
        graph_namespace: IdentifierStr = "augur_corpus",
        artifact_class: ShortText | None = None,
        title_hint: ShortText = "Document Root",
    ) -> McpCompileDocumentReport:
        doc_args = (content_text, input_path, graph_namespace, artifact_class, title_hint)
        return await _execute_mcp_compile_doc(anchor, bundle, bedrock_manifest, doc_args)

    def _render_outline_tool(
        doc_sha256: Sha256HexStr,
        graph_namespace: IdentifierStr = "augur_corpus",
    ) -> McpOutlineReport:
        return _execute_mcp_render_outline(
            anchor,
            bundle,
            bedrock_manifest,
            doc_sha256,
            graph_namespace,
        )

    async def _correlate_corpus_tool(
        doc_sha256s: DocShaTuple,
        graph_namespace: IdentifierStr = "augur_corpus",
        compiler_model: IdentifierStr = "google:gemini-3.8-flash",
        adjudicator_model: IdentifierStr = "anthropic:claude-sonnet-4-6",
        top_k_candidates: BoundedBlockingTopK = 10,
    ) -> CorpusCorrelationReport:
        cfg = CorpusCorrelatorConfig(
            graph_namespace=graph_namespace,
            compiler_model=compiler_model,
            adjudicator_model=adjudicator_model,
            top_k_candidates=top_k_candidates,
        )
        return await _execute_mcp_correlate(anchor, bundle, bedrock_manifest, doc_sha256s, cfg)

    server.add_tool(
        _compile_doc_tool,
        name="augur_compile_document",
        title="Compile UTF-8 Document Into Checkpointed Epistemic Subgraph",
        description="Run 3-pass compiler into bedrock CorpusGraphPort and return zero-LLM outline.",
        annotations=_GRAPH_READ_ANNOTATIONS,
        structured_output=True,
    )
    server.add_tool(
        _render_outline_tool,
        name="augur_render_outline",
        title="Render Deterministic Zero-LLM Outline From Document Subgraph",
        description="Render hierarchical prose-stripped outline from a sealed doc_sha256 subgraph.",
        annotations=_GRAPH_READ_ANNOTATIONS,
        structured_output=True,
    )
    server.add_tool(
        _correlate_corpus_tool,
        name="augur_correlate_corpus",
        title="Correlate Multi-Document Subgraphs Into Vetted G_Sigma Facts",
        description="Fuse entities, contract root witnesses, adjudicate claims, and commit CAS.",
        annotations=_GRAPH_READ_ANNOTATIONS,
        structured_output=True,
    )
