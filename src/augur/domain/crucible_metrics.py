"""Pure Z3 outline-compression kernel and frozen crucible benchmark telemetry schemas."""

from typing import Annotated, Final

import icontract
from bedrock.domain import PositiveCasVersion, Sha256HexStr
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    IdentifierStr,
    NonNegativeInt,
    PositiveInt,
    jezz_callable,
)
from pydantic import BaseModel, Field

from augur.domain.graph_schema import FactNode, GraphEdge

MAX_OUTLINE_COMPRESSION_INPUT_BYTES: Final[int] = 16_777_216
MAX_BACKPATCH_STATEMENT_COUNT: Final[int] = 100_000

type BasisPointsInt = Annotated[int, Field(ge=0, le=10_000)]
type KindCountMap = Annotated[dict[IdentifierStr, NonNegativeInt], Field(max_length=32)]


@jezz_callable
@icontract.require(
    lambda raw_byte_len, outline_byte_len: (
        1 <= raw_byte_len <= 16_777_216 and 0 <= outline_byte_len <= 16_777_216
    )
)
@icontract.ensure(lambda result: 0 <= result <= 10_000)
def compute_outline_compression_bps(
    raw_byte_len: PositiveInt,
    outline_byte_len: NonNegativeInt,
) -> BasisPointsInt:
    """Compute outline-to-raw byte ratio in clamped basis points ``[0, 10_000]``."""
    return min(10_000, (outline_byte_len * 10_000) // raw_byte_len)


@jezz_callable
@icontract.require(
    lambda feature_stmt_freq, total_statements: (
        1 <= feature_stmt_freq <= total_statements <= 100_000
    )
)
@icontract.ensure(
    lambda feature_stmt_freq, total_statements, result: (
        result == (feature_stmt_freq <= 2 or (feature_stmt_freq * 100 <= total_statements * 35))
    )
)
def is_discriminative_backpatch_feature(
    feature_stmt_freq: PositiveInt,
    total_statements: PositiveInt,
) -> bool:
    """Return True iff a referent or token is selective enough for Pass 3 caveat back-patching."""
    return feature_stmt_freq <= 2 or (feature_stmt_freq * 100 <= total_statements * 35)


class CorpusCorrelationReport(BaseModel):
    """Sealed report returned after committing FactNodes and cross-doc edges to G_Sigma."""

    model_config = STRICT_FROZEN_CONFIG

    graph_namespace: IdentifierStr
    correlated_doc_count: NonNegativeInt
    overlay_version: PositiveCasVersion
    promoted_facts: Annotated[
        tuple[FactNode, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=1024),
    ] = ()
    overlay_edges: Annotated[
        tuple[GraphEdge, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=4096),
    ] = ()


class CrucibleDocumentMetrics(BaseModel):
    """Per-document 3-pass compiler telemetry receipt for empirical crucible runs."""

    model_config = STRICT_FROZEN_CONFIG

    doc_id: IdentifierStr
    doc_sha256: Sha256HexStr
    raw_bytes: PositiveInt
    outline_bytes: NonNegativeInt
    outline_compression_bps: BasisPointsInt
    window_count: NonNegativeInt
    retry_count: NonNegativeInt
    node_counts_by_kind: KindCountMap = Field(default_factory=dict)
    edge_counts_by_kind: KindCountMap = Field(default_factory=dict)
    backpatched_scope_edges: NonNegativeInt = 0


class CrucibleBenchmarkReport(BaseModel):
    """Aggregate multi-document crucible compilation and G_Sigma correlation report."""

    model_config = STRICT_FROZEN_CONFIG

    graph_namespace: IdentifierStr
    extractor_mode: IdentifierStr
    adjudicator_mode: IdentifierStr
    documents: Annotated[
        tuple[CrucibleDocumentMetrics, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=256),
    ]
    correlation_report: CorpusCorrelationReport
    mean_compression_bps: BasisPointsInt
    total_window_retries: NonNegativeInt


def _format_doc_metrics_row(doc: CrucibleDocumentMetrics) -> str:
    node_total = sum(doc.node_counts_by_kind.values())
    edge_total = sum(doc.edge_counts_by_kind.values())
    return (
        f"| `{doc.doc_id}` | `{doc.doc_sha256[:12]}` | {doc.raw_bytes} | "
        f"{doc.outline_bytes} | {doc.outline_compression_bps} | {doc.window_count} | "
        f"{doc.retry_count} | {node_total} | {edge_total} | {doc.backpatched_scope_edges} |"
    )


@jezz_callable
def render_crucible_benchmark_markdown(report: CrucibleBenchmarkReport) -> BoundedText:
    """Render a concise deterministic Markdown summary table for ``CrucibleBenchmarkReport``."""
    corr = report.correlation_report
    lines = [
        f"# Augur Crucible Benchmark Report (`{report.graph_namespace}`)",
        f"- **Extractor Mode:** `{report.extractor_mode}`",
        f"- **Adjudicator Mode:** `{report.adjudicator_mode}`",
        f"- **Mean Outline Compression:** `{report.mean_compression_bps} bps`",
        f"- **Total Window Retries:** `{report.total_window_retries}`",
        (
            f"- **Correlation (`G_Sigma` v{corr.overlay_version}):** "
            f"`{corr.correlated_doc_count}` docs, "
            f"`{len(corr.promoted_facts)}` promoted facts, "
            f"`{len(corr.overlay_edges)}` overlay edges"
        ),
        "",
        "## Per-Document Compilation Telemetry",
        (
            "| Doc ID | SHA-256 | Raw B | Outline B | Compression (bps) | Windows | Retries "
            "| Nodes | Edges | Backpatched Scopes |"
        ),
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(_format_doc_metrics_row(doc) for doc in report.documents),
    ]
    if corr.promoted_facts:
        lines.extend(
            [
                "",
                "## Promoted `G_Sigma` Facts",
                "| Fact Subtype | Root Witnesses | Supporting Docs | Canonical Outline |",
                "| :--- | ---: | ---: | :--- |",
                *(
                    f"| `{f.subtype}` | {f.independent_root_witness_count} | "
                    f"{f.supporting_artifact_count} | {f.canonical_outline[:140]} |"
                    for f in corr.promoted_facts[:32]
                ),
            ]
        )
    return "\n".join(lines)[:65_536]
