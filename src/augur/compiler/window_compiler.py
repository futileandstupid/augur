"""Pass 2 <= 6,000-byte leaf window partitioner, anchor resolver, and CAS checkpointer."""

import asyncio
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final

from alloy.domain import UuidV5Str, encode_jcs_arbitrary
from bedrock.domain import OperationalStatePort, ProvenanceSpan, Sha256HexStr
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    InstanceGuard,
    LoopBudget,
    NonNegativeInt,
    PositiveInt,
    jezz_callable,
)
from pydantic import BaseModel, Field

from augur.compiler._extractors import (
    CompilerWindowInput,
    DeterministicRuleWindowExtractor,
    DraftEventSpec,
    DraftStatementSpec,
    WindowExtractionDraft,
    WindowExtractionPort,
)
from augur.compiler.spine import BibliographyWorkEntry, DocumentSpine
from augur.domain import (
    ActorNode,
    EdgeKind,
    EventNode,
    GraphEdge,
    GraphNode,
    ReferentNode,
    ScopeNode,
    StatementNode,
    TemporalNode,
    derive_graph_edge_id,
    derive_graph_node_id,
)
from augur.kernel import BoundedBlobBytes, canonicalize_quote_text, resolve_anchor_utf8_span

MAX_COMPILER_WINDOW_BYTES: Final[int] = 6_000
COMPILER_CHECKPOINT_NAMESPACE: Final[str] = "augur_doc_compiler_v1"
_WINDOW_LOOKBACK_BYTES: Final[int] = 800

type GuardedStateStore = Annotated[OperationalStatePort, InstanceGuard(OperationalStatePort)]
type GuardedWindowExtractor = Annotated[WindowExtractionPort, InstanceGuard(WindowExtractionPort)]
type BoundedWindowConcurrency = Annotated[int, Field(ge=1, le=16)]


class WindowCheckpointPayload(BaseModel):
    """Idempotent serialized node/edge checkpoint persisted per Pass 2 window in bedrock."""

    model_config = STRICT_FROZEN_CONFIG

    doc_sha256: Sha256HexStr
    section_id: UuidV5Str
    window_index: NonNegativeInt
    window_start_byte: NonNegativeInt
    window_end_byte: PositiveInt
    nodes: Annotated[
        tuple[GraphNode, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=1024),
    ] = ()
    edges: Annotated[
        tuple[GraphEdge, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=2048),
    ] = ()


def _clean_unique_tokens(raw_tokens: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(tok.strip() for tok in raw_tokens if tok.strip()))


def _choose_utf8_window_end(raw_bytes: bytes, start_b: int, limit_end: int) -> int:
    cand = min(limit_end, start_b + MAX_COMPILER_WINDOW_BYTES)
    if cand >= limit_end:
        return limit_end
    utf8_end = cand
    for _ in range(4):
        if utf8_end <= start_b or (raw_bytes[utf8_end] & 0xC0) != 0x80:
            break
        utf8_end -= 1
    floor = max(start_b + ((MAX_COMPILER_WINDOW_BYTES * 2) // 3), utf8_end - _WINDOW_LOOKBACK_BYTES)
    slice_buf = raw_bytes[floor:utf8_end]
    for sep in (b"\n\n", b"\n", b". ", b" "):
        pos = slice_buf.rfind(sep)
        if pos >= 0:
            return floor + pos + len(sep)
    return max(start_b + 1, utf8_end)


def _partition_spine_into_windows(
    spine: DocumentSpine,
    stored_blob: bytes,
) -> list[CompilerWindowInput]:
    windows: list[CompilerWindowInput] = []
    sec_win_counts: dict[str, int] = {}
    for p_span in spine.prose_spans:
        cursor = p_span.start_byte
        budget = LoopBudget(max_steps=((p_span.end_byte - p_span.start_byte) // 256) + 16)
        while cursor < p_span.end_byte:
            budget.tick()
            end_b = _choose_utf8_window_end(stored_blob, cursor, p_span.end_byte)
            win_text = stored_blob[cursor:end_b].decode("utf-8")
            if win_text.strip():
                w_idx = sec_win_counts.get(p_span.section_id, 0)
                sec_win_counts[p_span.section_id] = w_idx + 1
                windows.append(
                    CompilerWindowInput(
                        doc_sha256=spine.doc_sha256,
                        artifact_uri=spine.artifact_uri,
                        section_id=p_span.section_id,
                        section_subtype=p_span.section_subtype,
                        section_breadcrumb=p_span.breadcrumb,
                        window_index=w_idx,
                        window_start_byte=cursor,
                        window_end_byte=end_b,
                        window_text=win_text,
                        symbol_table=spine.symbol_table,
                    )
                )
            cursor = end_b
    return windows


def _resolve_window_anchor_span(
    stored_blob: bytes,
    window: CompilerWindowInput,
    anchor: str,
) -> ProvenanceSpan:
    try:
        s_byte, e_byte = resolve_anchor_utf8_span(
            stored_blob,
            anchor,
            window_start_byte=window.window_start_byte,
            window_end_byte=window.window_end_byte,
        )
    except ValueError as exc:
        if "not found" not in str(exc):
            raise
        s_byte, e_byte = resolve_anchor_utf8_span(stored_blob, anchor)
    return ProvenanceSpan(
        artifact_uri=window.artifact_uri,
        artifact_sha256=window.doc_sha256,
        start_byte=s_byte,
        end_byte=e_byte,
    )


def _verify_verbatim_quote_against_blob(
    stored_blob: bytes,
    window: CompilerWindowInput,
    verbatim_quote: str | None,
    stmt_key: str,
) -> None:
    if verbatim_quote is None:
        return
    canon_q = canonicalize_quote_text(verbatim_quote)
    win_slice = stored_blob[window.window_start_byte : window.window_end_byte].decode("utf-8")
    if not canon_q or canon_q not in canonicalize_quote_text(win_slice):
        msg = (
            f"Window ({window.section_id}:{window.window_index}) statement '{stmt_key}' "
            f"verbatim_quote '{verbatim_quote[:80]}' fails verbatim verification (INV-GRAPH-003)."
        )
        raise ValueError(msg)


def _make_doc_edge(
    src_id: str,
    dst_id: str,
    kind: EdgeKind,
    doc_sha: str,
    role: str = "",
) -> GraphEdge:
    return GraphEdge(
        edge_id=derive_graph_edge_id(
            source_id=src_id,
            target_id=dst_id,
            edge_kind=kind,
            edge_role=role,
            doc_sha256=doc_sha,
        ),
        source_id=src_id,
        target_id=dst_id,
        edge_kind=kind,
        edge_role=role,
        doc_sha256=doc_sha,
    )


def _materialize_supporting_vertices(
    draft: WindowExtractionDraft,
    window: CompilerWindowInput,
    stored_blob: bytes,
    key_to_id: dict[str, str],
) -> list[GraphNode]:
    doc_sha = window.doc_sha256
    win_tag = f"{window.section_id}:{window.window_index}"
    nodes: list[GraphNode] = []
    for act in draft.actors:
        sp = _resolve_window_anchor_span(stored_blob, window, act.verbatim_anchor)
        aid = derive_graph_node_id(
            kind="actor",
            subtype=act.subtype,
            canonical_key=f"{win_tag}:{act.key}:{act.canonical_name}",
            doc_sha256=doc_sha,
        )
        key_to_id[act.key] = aid
        nodes.append(
            ActorNode(
                node_id=aid,
                doc_sha256=doc_sha,
                subtype=act.subtype,
                canonical_name=act.canonical_name,
                aliases=_clean_unique_tokens(act.aliases),
                external_ids=_clean_unique_tokens(act.external_ids),
                authorial_role=act.authorial_role,
                provenance_spans=(sp,),
            )
        )
    for ref in draft.referents:
        sp = _resolve_window_anchor_span(stored_blob, window, ref.verbatim_anchor)
        rid = derive_graph_node_id(
            kind="referent",
            subtype=ref.subtype,
            canonical_key=f"{win_tag}:{ref.key}:{ref.canonical_name}",
            doc_sha256=doc_sha,
        )
        key_to_id[ref.key] = rid
        nodes.append(
            ReferentNode(
                node_id=rid,
                doc_sha256=doc_sha,
                subtype=ref.subtype,
                canonical_name=ref.canonical_name,
                aliases=_clean_unique_tokens(ref.aliases),
                identifiers=_clean_unique_tokens(ref.identifiers),
                quantity_value=ref.quantity_value,
                quantity_unit=ref.quantity_unit,
                provenance_spans=(sp,),
            )
        )
    for tmp in draft.temporals:
        sp = _resolve_window_anchor_span(stored_blob, window, tmp.verbatim_anchor)
        tid = derive_graph_node_id(
            kind="temporal",
            subtype=tmp.subtype,
            canonical_key=f"{win_tag}:{tmp.key}:{tmp.raw_token}",
            doc_sha256=doc_sha,
        )
        key_to_id[tmp.key] = tid
        nodes.append(
            TemporalNode(
                node_id=tid,
                doc_sha256=doc_sha,
                subtype=tmp.subtype,
                iso_start=tmp.iso_start,
                iso_end=tmp.iso_end,
                granularity=tmp.granularity,
                raw_token=tmp.raw_token,
                provenance_spans=(sp,),
            )
        )
    for scp in draft.scopes:
        sp = _resolve_window_anchor_span(stored_blob, window, scp.verbatim_anchor)
        sc_id = derive_graph_node_id(
            kind="scope",
            subtype=scp.subtype,
            canonical_key=f"{win_tag}:{scp.key}:{scp.constraint_outline}",
            doc_sha256=doc_sha,
        )
        key_to_id[scp.key] = sc_id
        nodes.append(
            ScopeNode(
                node_id=sc_id,
                doc_sha256=doc_sha,
                subtype=scp.subtype,
                constraint_outline=scp.constraint_outline,
                provenance_spans=(sp,),
            )
        )
    return nodes


@dataclass(frozen=True)
class _WindowWiringCtx:
    """Window-scoped key resolution and bibliography context for edge assembly."""

    window: CompilerWindowInput
    key_to_id: Mapping[str, str]
    bib_by_key: Mapping[str, BibliographyWorkEntry]


def _wire_statement_edges(
    stmt_id: str,
    spec: DraftStatementSpec,
    ctx: _WindowWiringCtx,
    nodes_out: list[GraphNode],
    edges_out: list[GraphEdge],
) -> None:
    doc_sha = ctx.window.doc_sha256
    edges_out.append(
        _make_doc_edge(ctx.window.section_id, stmt_id, EdgeKind.CONTAINS_ITEM, doc_sha)
    )
    for ak in _clean_unique_tokens(spec.actor_keys):
        if (aid := ctx.key_to_id.get(ak)) is not None:
            edges_out.append(_make_doc_edge(stmt_id, aid, EdgeKind.ASSERTED_BY, doc_sha))
    for rk in _clean_unique_tokens(spec.referent_keys):
        if (rid := ctx.key_to_id.get(rk)) is not None:
            edges_out.append(_make_doc_edge(stmt_id, rid, EdgeKind.ABOUT_REFERENT, doc_sha))
    for tk in _clean_unique_tokens(spec.temporal_keys):
        if (tid := ctx.key_to_id.get(tk)) is not None:
            edges_out.append(_make_doc_edge(stmt_id, tid, EdgeKind.AT_TIME, doc_sha))
    for sk in _clean_unique_tokens(spec.scope_keys):
        if (sid := ctx.key_to_id.get(sk)) is not None:
            edges_out.append(_make_doc_edge(stmt_id, sid, EdgeKind.SCOPED_BY, doc_sha))
    for bk in _clean_unique_tokens(spec.cited_bib_keys):
        bib = ctx.bib_by_key.get(bk)
        if bib is not None:
            nodes_out.append(bib.referent_node)
            edges_out.append(
                _make_doc_edge(
                    stmt_id,
                    bib.referent_node.node_id,
                    EdgeKind.DERIVES_FROM_OR_CITES,
                    doc_sha,
                )
            )


def _wire_event_edges(
    evt_id: str,
    spec: DraftEventSpec,
    window: CompilerWindowInput,
    key_to_id: Mapping[str, str],
    edges_out: list[GraphEdge],
) -> None:
    doc_sha = window.doc_sha256
    edges_out.append(_make_doc_edge(window.section_id, evt_id, EdgeKind.CONTAINS_ITEM, doc_sha))
    for ak in _clean_unique_tokens(spec.actor_keys):
        if (aid := key_to_id.get(ak)) is not None:
            edges_out.append(_make_doc_edge(evt_id, aid, EdgeKind.PARTICIPANT, doc_sha))
    for rk in _clean_unique_tokens(spec.referent_keys):
        if (rid := key_to_id.get(rk)) is not None:
            edges_out.append(_make_doc_edge(evt_id, rid, EdgeKind.ABOUT_REFERENT, doc_sha))
    for tk in _clean_unique_tokens(spec.temporal_keys):
        if (tid := key_to_id.get(tk)) is not None:
            edges_out.append(_make_doc_edge(evt_id, tid, EdgeKind.AT_TIME, doc_sha))
    for sk in _clean_unique_tokens(spec.scope_keys):
        if (sid := key_to_id.get(sk)) is not None:
            edges_out.append(_make_doc_edge(evt_id, sid, EdgeKind.SCOPED_BY, doc_sha))


def _materialize_window_checkpoint(
    draft: WindowExtractionDraft,
    window: CompilerWindowInput,
    stored_blob: bytes,
    bib_by_key: Mapping[str, BibliographyWorkEntry],
) -> WindowCheckpointPayload:
    doc_sha = window.doc_sha256
    win_tag = f"{window.section_id}:{window.window_index}"
    key_to_id: dict[str, str] = {}
    nodes = _materialize_supporting_vertices(draft, window, stored_blob, key_to_id)
    edges: list[GraphEdge] = []

    wiring_ctx = _WindowWiringCtx(window=window, key_to_id=key_to_id, bib_by_key=bib_by_key)
    for stmt in draft.statements:
        _verify_verbatim_quote_against_blob(stored_blob, window, stmt.verbatim_quote, stmt.key)
        sp = _resolve_window_anchor_span(stored_blob, window, stmt.verbatim_anchor)
        sid = derive_graph_node_id(
            kind="statement",
            subtype=stmt.subtype,
            canonical_key=f"{win_tag}:{stmt.key}:{sp.start_byte}:{stmt.outline_clause}",
            doc_sha256=doc_sha,
        )
        key_to_id[stmt.key] = sid
        nodes.append(
            StatementNode(
                node_id=sid,
                doc_sha256=doc_sha,
                subtype=stmt.subtype,
                outline_clause=stmt.outline_clause,
                polarity=stmt.polarity,
                evidential_basis=stmt.evidential_basis,
                modality_bps=stmt.modality_bps,
                verbatim_quote=stmt.verbatim_quote,
                provenance_spans=(sp,),
            )
        )
        _wire_statement_edges(sid, stmt, wiring_ctx, nodes, edges)

    for evt in draft.events:
        sp = _resolve_window_anchor_span(stored_blob, window, evt.verbatim_anchor)
        eid = derive_graph_node_id(
            kind="event",
            subtype=evt.subtype,
            canonical_key=f"{win_tag}:{evt.key}:{sp.start_byte}:{evt.outline_verb_phrase}",
            doc_sha256=doc_sha,
        )
        key_to_id[evt.key] = eid
        nodes.append(
            EventNode(
                node_id=eid,
                doc_sha256=doc_sha,
                subtype=evt.subtype,
                outline_verb_phrase=evt.outline_verb_phrase,
                polarity=evt.polarity,
                provenance_spans=(sp,),
            )
        )
        _wire_event_edges(eid, evt, window, key_to_id, edges)

    for rel in draft.relations:
        src_id = key_to_id.get(rel.source_key)
        dst_id = key_to_id.get(rel.target_key)
        if src_id is not None and dst_id is not None and src_id != dst_id:
            edges.append(_make_doc_edge(src_id, dst_id, rel.edge_kind, doc_sha, rel.edge_role))

    attached_scope_ids = {e.target_id for e in edges if e.edge_kind == EdgeKind.SCOPED_BY}
    filtered_nodes = tuple(
        dict.fromkeys(
            n for n in nodes if not isinstance(n, ScopeNode) or n.node_id in attached_scope_ids
        )
    )
    filtered_edges = tuple(dict.fromkeys(edges))
    return WindowCheckpointPayload(
        doc_sha256=doc_sha,
        section_id=window.section_id,
        window_index=window.window_index,
        window_start_byte=window.window_start_byte,
        window_end_byte=window.window_end_byte,
        nodes=filtered_nodes,
        edges=filtered_edges,
    )


def _checkpoint_state_key(window: CompilerWindowInput) -> str:
    return f"{window.doc_sha256}:{window.section_id}:{window.window_index}"


def _persist_window_checkpoint(
    payload: WindowCheckpointPayload,
    s_key: str,
    state_store: OperationalStatePort,
) -> None:
    jcs_bytes = encode_jcs_arbitrary(payload.model_dump(mode="json")).encode("utf-8")
    now_ms = max(0, int(time.time() * 1000))
    _ = state_store.put_state_cas(
        COMPILER_CHECKPOINT_NAMESPACE,
        s_key,
        jcs_bytes,
        expected_version=0,
        updated_at_epoch_ms=now_ms,
    )


@dataclass(frozen=True)
class _ConcurrentWindowCtx:
    """Shared read-only compilation context for bounded concurrent window workers."""

    stored_blob: bytes
    bib_by_key: Mapping[str, BibliographyWorkEntry]
    state_store: OperationalStatePort
    extractor: WindowExtractionPort
    semaphore: asyncio.Semaphore


async def _compile_windows_concurrent(
    windows: Sequence[CompilerWindowInput],
    ctx: _ConcurrentWindowCtx,
) -> tuple[WindowCheckpointPayload, ...]:
    results: list[WindowCheckpointPayload | None] = [None] * len(windows)
    pending: list[tuple[int, CompilerWindowInput, str]] = []
    budget = LoopBudget(max_steps=len(windows) + 4)
    for pos, window in enumerate(windows):
        budget.tick()
        s_key = _checkpoint_state_key(window)
        existing = ctx.state_store.get_state(COMPILER_CHECKPOINT_NAMESPACE, s_key)
        if existing is not None:
            results[pos] = WindowCheckpointPayload.model_validate_json(existing.payload_bytes)
        else:
            pending.append((pos, window, s_key))

    async def _run_single(pos: int, win: CompilerWindowInput, key: str) -> None:
        async with ctx.semaphore:
            draft = await ctx.extractor.extract_window(win)
        payload = _materialize_window_checkpoint(draft, win, ctx.stored_blob, ctx.bib_by_key)
        _persist_window_checkpoint(payload, key, ctx.state_store)
        results[pos] = payload

    if pending:
        await asyncio.gather(*(_run_single(pos, win, key) for pos, win, key in pending))
    return tuple(item for item in results if item is not None)


@jezz_callable
async def compile_document_windows(
    spine: DocumentSpine,
    stored_blob: BoundedBlobBytes,
    *,
    state_store: GuardedStateStore,
    extractor: GuardedWindowExtractor | None = None,
    max_concurrency: BoundedWindowConcurrency = 1,
) -> tuple[WindowCheckpointPayload, ...]:
    """Execute Pass 2 <= 6,000-byte leaf window compilation with OperationalStatePort resume."""
    active_extractor: WindowExtractionPort = (
        extractor if extractor is not None else DeterministicRuleWindowExtractor()
    )
    windows = _partition_spine_into_windows(spine, stored_blob)
    bib_by_key = {b.cite_key: b for b in spine.symbol_table.bibliography_entries}
    if max_concurrency > 1:
        conc_ctx = _ConcurrentWindowCtx(
            stored_blob=stored_blob,
            bib_by_key=bib_by_key,
            state_store=state_store,
            extractor=active_extractor,
            semaphore=asyncio.Semaphore(int(max_concurrency)),
        )
        return await _compile_windows_concurrent(windows, conc_ctx)

    batches: list[WindowCheckpointPayload] = []
    budget = LoopBudget(max_steps=len(windows) + 4)
    idx = 0
    while idx < len(windows):
        budget.tick()
        window = windows[idx]
        idx += 1
        s_key = _checkpoint_state_key(window)
        existing = state_store.get_state(COMPILER_CHECKPOINT_NAMESPACE, s_key)
        if existing is not None:
            batches.append(WindowCheckpointPayload.model_validate_json(existing.payload_bytes))
            continue
        draft = await active_extractor.extract_window(window)
        payload = _materialize_window_checkpoint(draft, window, stored_blob, bib_by_key)
        _persist_window_checkpoint(payload, s_key, state_store)
        batches.append(payload)
    return tuple(batches)
