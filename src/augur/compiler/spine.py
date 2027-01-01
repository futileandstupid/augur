"""Pass 1 streaming section spine segmentation and DocumentSymbolTable extractor (INV-GRAPH-003)."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Final

from alloy.domain import UuidV5Str
from bedrock.domain import ProvenanceSpan, Sha256HexStr
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    LoopBudget,
    NonNegativeInt,
    PositiveInt,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, Field

from augur.domain import (
    ArtifactSourceClass,
    EdgeKind,
    GraphEdge,
    ReferentNode,
    SectionDepthInt,
    SectionNode,
    SectionSubtypeLiteral,
    ShortTextTuple64,
    WireArtifactSourceClass,
    derive_graph_edge_id,
    derive_graph_node_id,
)
from augur.kernel import BoundedBlobBytes, extract_canonical_identifiers, resolve_anchor_utf8_span

_FALLBACK_CHUNK_BYTES: Final[int] = 5_500
_ATX_HEADING_RE: Final[re.Pattern[str]] = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_RFC_HEADING_RE: Final[re.Pattern[str]] = re.compile(
    r"^(\d+(?:\.\d+)*)\.\s+([A-Z][A-Za-z0-9 ,:/()_-]{1,110})\s*$"
)
_HTML_HEADING_RE: Final[re.Pattern[str]] = re.compile(
    r"<h([1-6])\b[^>]*>(.*?)</h\1>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_STRIP_RE: Final[re.Pattern[str]] = re.compile(r"<[^>]+>")
_HTML_BLOCK_BREAK_RE: Final[re.Pattern[str]] = re.compile(
    r"</?(?:p|li|div|br|h[1-6])\b[^>]*>",
    flags=re.IGNORECASE,
)
_ACADEMIC_HEADINGS: Final[Mapping[str, SectionSubtypeLiteral]] = MappingProxyType(
    {
        "abstract": "abstract",
        "executive summary": "abstract",
        "introduction": "background",
        "background": "background",
        "related work": "background",
        "prior work": "background",
        "methodology": "methodology",
        "methods": "methodology",
        "materials and methods": "methodology",
        "results": "findings",
        "findings": "findings",
        "normative specification": "normative_spec",
        "discussion": "discussion",
        "conclusion": "discussion",
        "conclusions": "discussion",
        "limitations": "limitations",
        "security considerations": "limitations",
        "references": "bibliography",
        "normative references": "bibliography",
        "informative references": "bibliography",
        "bibliography": "bibliography",
    }
)
_ACRONYM_DEF_RE: Final[re.Pattern[str]] = re.compile(
    r"\b([A-Z][A-Za-z0-9/-]+(?:\s+(?:of|for|and|the|[A-Z][A-Za-z0-9/-]+)){1,6})\s+"
    r"\(([A-Z][A-Z0-9-]{1,11})\)"
)
_BIB_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(\[[A-Za-z0-9_.-]{1,24}\])\s+(.{8,400})\s*$"
)
_CUSTOM_TAG_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"\b((?:irc|irs|fec|crs|rfc):[A-Za-z0-9_.-]+)\b",
    flags=re.IGNORECASE,
)
_RFC_CITE_RE: Final[re.Pattern[str]] = re.compile(r"\bRFC\s+(\d{3,5})\b")
_ASSERTED_DATE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:Asserted-Date:\s*(\d{4}-\d{2}-\d{2})|\b((?:January|February|March|April|May|June|"
    r"July|August|September|October|November|December)\s+(?:19|20)\d{2})\b)"
)
_ORG_CANDIDATE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b([A-Z][A-Za-z0-9&]+(?:\s+(?:of|for|and|[A-Z][A-Za-z0-9&.-]+)){1,5})\b"
)


@dataclass(frozen=True)
class _RawHeadingMark:
    """Byte-offset heading anchor detected during Pass 1 lexical scan."""

    level: int
    heading: str
    start_byte: int
    body_start_byte: int
    is_rfc_numbered: bool = False


@dataclass(frozen=True)
class _SectionDocCtx:
    """Document provenance context shared across Pass 1 SectionNode constructors."""

    doc_sha256: str
    artifact_uri: str
    artifact_class: ArtifactSourceClass


class DefinedTermEntry(BaseModel):
    """Defined acronym or domain term captured into ``DocumentSymbolTable``."""

    model_config = STRICT_FROZEN_CONFIG

    term: ShortText
    expansion: ShortText


class BibliographyWorkEntry(BaseModel):
    """Parsed reference entry mapping ``[k]`` / ``[RFC...]`` onto an external_work ReferentNode."""

    model_config = STRICT_FROZEN_CONFIG

    cite_key: ShortText
    raw_entry: ShortText
    identifiers: ShortTextTuple64 = ()
    referent_node: ReferentNode


class SectionProseSpan(BaseModel):
    """Direct uncovered UTF-8 prose interval belonging to ``section_id`` for Pass 2 windowing."""

    model_config = STRICT_FROZEN_CONFIG

    section_id: UuidV5Str
    section_subtype: SectionSubtypeLiteral
    breadcrumb: ShortText
    start_byte: NonNegativeInt
    end_byte: PositiveInt


class DocumentSymbolTable(BaseModel):
    """Pass 1 document-wide symbol table threaded into every Pass 2 window prompt/extractor."""

    model_config = STRICT_FROZEN_CONFIG

    doc_sha256: Sha256HexStr
    artifact_uri: ShortText
    artifact_class: WireArtifactSourceClass
    asserted_time: ShortText | None = None
    defined_terms: Annotated[
        tuple[DefinedTermEntry, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=256),
    ] = ()
    recurring_actors: ShortTextTuple64 = ()
    bibliography_entries: Annotated[
        tuple[BibliographyWorkEntry, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=256),
    ] = ()


class DocumentSpine(BaseModel):
    """Pass 1 hierarchical SectionNode spine, CONTAINS_SECTION edges, and prose intervals."""

    model_config = STRICT_FROZEN_CONFIG

    doc_sha256: Sha256HexStr
    artifact_uri: ShortText
    root_section_id: UuidV5Str
    sections: Annotated[
        tuple[SectionNode, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=1024),
    ]
    section_edges: Annotated[
        tuple[GraphEdge, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=1024),
    ] = ()
    prose_spans: Annotated[
        tuple[SectionProseSpan, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=2048),
    ]
    symbol_table: DocumentSymbolTable


def _infer_artifact_source_class(text: str) -> ArtifactSourceClass:
    head = text[:8000]
    if "Request for Comments:" in head or "Normative Specification" in head or "CRS R" in head:
        return ArtifactSourceClass.NORMATIVE_STANDARD
    if "arXiv:" in head or ("## Abstract" in text and "## Methodology" in text and "CI:" in text):
        return ArtifactSourceClass.PEER_REVIEWED_STUDY
    if "Investigative Report" in head or "ProPublica" in head:
        return ArtifactSourceClass.INVESTIGATIVE_REPORT
    if "SAE J1349" in text or "Powertrain Engineering" in head:
        return ArtifactSourceClass.VENDOR_CLAIM
    if "telemetry trace" in head.lower() or "operational trace" in head.lower():
        return ArtifactSourceClass.OPERATIONAL_TRACE
    return ArtifactSourceClass.INVESTIGATIVE_REPORT


def _classify_heading_subtype(heading: str, *, is_rfc: bool) -> SectionSubtypeLiteral:
    norm = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", heading).strip().lower()
    exact = _ACADEMIC_HEADINGS.get(norm)
    if exact is not None:
        return exact
    if any(tok in norm for tok in ("limitation", "caveat", "security consideration")):
        return "limitations"
    if any(tok in norm for tok in ("reference", "bibliography")):
        return "bibliography"
    if norm.startswith(("appendix", "annex")):
        return "appendix"
    if any(tok in norm for tok in ("method", "experimental")):
        return "methodology"
    if any(tok in norm for tok in ("background", "related work", "introduction")):
        return "background"
    if is_rfc or any(tok in norm for tok in ("normative", "statutory", "specification")):
        return "normative_spec"
    return "findings"


def _scan_html_headings(raw_bytes: bytes, text: str) -> list[_RawHeadingMark]:
    marks: list[_RawHeadingMark] = []
    for match in _HTML_HEADING_RE.finditer(text):
        lvl = int(match.group(1))
        clean_title = _HTML_TAG_STRIP_RE.sub("", match.group(2)).strip()
        if not clean_title:
            continue
        b_start = len(text[: match.start()].encode("utf-8"))
        b_body = len(text[: match.end()].encode("utf-8"))
        if b_start < len(raw_bytes):
            marks.append(
                _RawHeadingMark(lvl, clean_title[:200], b_start, min(len(raw_bytes), b_body))
            )
    return marks


def _parse_single_line_heading(stripped: str) -> tuple[int, str, bool] | None:
    atx = _ATX_HEADING_RE.match(stripped)
    if atx is not None:
        return len(atx.group(1)), atx.group(2).strip()[:200], False
    rfc = _RFC_HEADING_RE.match(stripped)
    if rfc is not None:
        dots = rfc.group(1).count(".")
        return min(6, dots + 1), f"{rfc.group(1)}. {rfc.group(2).strip()}"[:200], True
    acad_key = stripped.rstrip(":").lower()
    if acad_key in _ACADEMIC_HEADINGS and stripped[0].isupper():
        return 1, stripped.rstrip(":")[:200], False
    return None


def _scan_line_headings(raw_bytes: bytes) -> list[_RawHeadingMark]:
    marks: list[_RawHeadingMark] = []
    cursor = 0
    for raw_line in raw_bytes.splitlines(keepends=True):
        line_len = len(raw_line)
        decoded = raw_line.decode("utf-8").strip()
        parsed = _parse_single_line_heading(decoded) if decoded else None
        if parsed is not None:
            lvl, title, is_rfc = parsed
            marks.append(_RawHeadingMark(lvl, title, cursor, cursor + line_len, is_rfc))
        cursor += line_len
    return marks


def _extract_root_title_and_marks(
    raw_bytes: bytes,
    text: str,
    title_hint: str,
) -> tuple[str, int, list[_RawHeadingMark]]:
    html_marks = _scan_html_headings(raw_bytes, text)
    marks = html_marks if html_marks else _scan_line_headings(raw_bytes)
    if not marks:
        return title_hint, 0, []
    first = marks[0]
    has_only_one_level1 = sum(1 for m in marks if m.level == 1) == 1 and len(marks) >= 2
    if first.level == 1 and has_only_one_level1 and first.start_byte == 0:
        shifted = [
            _RawHeadingMark(
                max(1, m.level - 1),
                m.heading,
                m.start_byte,
                m.body_start_byte,
                m.is_rfc_numbered,
            )
            for m in marks[1:]
        ]
        return first.heading, first.body_start_byte, shifted
    return title_hint, 0, marks


def _build_fallback_chunk_marks(raw_bytes: bytes) -> list[_RawHeadingMark]:
    total = len(raw_bytes)
    marks: list[_RawHeadingMark] = []
    cursor = 0
    idx = 1
    budget = LoopBudget(max_steps=(total // 512) + 16)
    while cursor < total:
        budget.tick()
        marks.append(_RawHeadingMark(1, f"Segment {idx}", cursor, cursor, False))
        next_pos = min(total, cursor + _FALLBACK_CHUNK_BYTES)
        if next_pos < total:
            nl = raw_bytes.rfind(b"\n", cursor + (_FALLBACK_CHUNK_BYTES // 2), next_pos)
            if nl > cursor:
                next_pos = nl + 1
        cursor = next_pos
        idx += 1
    return marks


def _make_section_node(
    ctx: _SectionDocCtx,
    subtype: SectionSubtypeLiteral,
    heading: str,
    depth_and_ordinal: tuple[SectionDepthInt, int],
    byte_bounds: tuple[int, int],
) -> SectionNode:
    depth, ordinal = depth_and_ordinal
    start_byte, end_byte = byte_bounds
    nid = derive_graph_node_id(
        kind="section",
        subtype=subtype,
        canonical_key=f"{ordinal}:{depth}:{start_byte}:{end_byte}:{heading}",
        doc_sha256=ctx.doc_sha256,
    )
    span = ProvenanceSpan(
        artifact_uri=ctx.artifact_uri,
        artifact_sha256=ctx.doc_sha256,
        start_byte=start_byte,
        end_byte=end_byte,
    )
    return SectionNode(
        node_id=nid,
        doc_sha256=ctx.doc_sha256,
        subtype=subtype,
        heading=heading,
        depth=depth,
        ordinal=ordinal,
        artifact_class=ctx.artifact_class,
        provenance_spans=(span,),
    )


def _compute_mark_end_bytes(marks: Sequence[_RawHeadingMark], total_bytes: int) -> list[int]:
    ends: list[int] = []
    for idx, mark in enumerate(marks):
        end_b = total_bytes
        for nxt in marks[idx + 1 :]:
            if nxt.level <= mark.level and nxt.start_byte > mark.start_byte:
                end_b = nxt.start_byte
                break
        ends.append(max(mark.start_byte + 1, end_b))
    return ends


def _pop_stack_to_parent(stack: list[tuple[int, SectionNode]], mark_level: int) -> SectionNode:
    pop_budget = LoopBudget(max_steps=len(stack) + 4)
    while len(stack) > 1 and stack[-1][0] >= mark_level:
        pop_budget.tick()
        stack.pop()
    return stack[-1][1]


def _assemble_section_hierarchy(
    raw_bytes: bytes,
    ctx: _SectionDocCtx,
    root_title: str,
    fm_start_byte: int,
    marks: Sequence[_RawHeadingMark],
) -> tuple[list[SectionNode], list[GraphEdge], dict[str, str], dict[str, int]]:
    total = len(raw_bytes)
    root = _make_section_node(ctx, "document_root", root_title, (0, 0), (0, total))
    sections: list[SectionNode] = [root]
    edges: list[GraphEdge] = []
    breadcrumbs: dict[str, str] = {root.node_id: root.heading}
    body_starts: dict[str, int] = {root.node_id: fm_start_byte}
    ordinal = 1

    has_fm = (
        bool(marks)
        and marks[0].start_byte > fm_start_byte
        and bool(raw_bytes[fm_start_byte : marks[0].start_byte].strip())
    )
    if has_fm:
        fm = _make_section_node(
            ctx,
            "frontmatter",
            "Frontmatter",
            (1, ordinal),
            (fm_start_byte, marks[0].start_byte),
        )
        ordinal += 1
        sections.append(fm)
        breadcrumbs[fm.node_id] = f"{root.heading} > Frontmatter"
        body_starts[fm.node_id] = fm_start_byte
        edges.append(_make_contains_sec_edge(root.node_id, fm.node_id, ctx.doc_sha256))

    active_marks = list(marks) if marks else _build_fallback_chunk_marks(raw_bytes)
    mark_ends = _compute_mark_end_bytes(active_marks, total)
    stack: list[tuple[int, SectionNode]] = [(0, root)]
    for mark, end_b in zip(active_marks, mark_ends, strict=True):
        parent_sec = _pop_stack_to_parent(stack, mark.level)
        depth: SectionDepthInt = min(16, len(stack))
        sub = _classify_heading_subtype(mark.heading, is_rfc=mark.is_rfc_numbered)
        sec = _make_section_node(ctx, sub, mark.heading, (depth, ordinal), (mark.start_byte, end_b))
        ordinal += 1
        sections.append(sec)
        breadcrumbs[sec.node_id] = f"{breadcrumbs[parent_sec.node_id]} > {sec.heading}"[:1024]
        body_starts[sec.node_id] = min(end_b, mark.body_start_byte)
        edges.append(_make_contains_sec_edge(parent_sec.node_id, sec.node_id, ctx.doc_sha256))
        stack.append((mark.level, sec))
    return sections, edges, breadcrumbs, body_starts


def _make_contains_sec_edge(parent_id: str, child_id: str, doc_sha256: str) -> GraphEdge:
    return GraphEdge(
        edge_id=derive_graph_edge_id(
            source_id=parent_id,
            target_id=child_id,
            edge_kind=EdgeKind.CONTAINS_SECTION,
            doc_sha256=doc_sha256,
        ),
        source_id=parent_id,
        target_id=child_id,
        edge_kind=EdgeKind.CONTAINS_SECTION,
        doc_sha256=doc_sha256,
    )


def _collect_single_section_prose_spans(
    raw_bytes: bytes,
    sec: SectionNode,
    kids: Sequence[SectionNode],
    breadcrumb: str,
    sec_start: int,
) -> list[SectionProseSpan]:
    out: list[SectionProseSpan] = []
    sec_end = sec.provenance_spans[0].end_byte
    cursor = sec_start
    for kid in sorted(kids, key=lambda c: c.provenance_spans[0].start_byte):
        k_start = kid.provenance_spans[0].start_byte
        if k_start > cursor and raw_bytes[cursor:k_start].strip():
            out.append(
                SectionProseSpan(
                    section_id=sec.node_id,
                    section_subtype=sec.subtype,
                    breadcrumb=breadcrumb,
                    start_byte=cursor,
                    end_byte=k_start,
                )
            )
        cursor = max(cursor, kid.provenance_spans[0].end_byte)
    if sec_end > cursor and raw_bytes[cursor:sec_end].strip():
        out.append(
            SectionProseSpan(
                section_id=sec.node_id,
                section_subtype=sec.subtype,
                breadcrumb=breadcrumb,
                start_byte=cursor,
                end_byte=sec_end,
            )
        )
    return out


def _compute_uncovered_prose_spans(
    raw_bytes: bytes,
    sections: Sequence[SectionNode],
    edges: Sequence[GraphEdge],
    breadcrumbs: Mapping[str, str],
    body_starts: Mapping[str, int],
) -> tuple[SectionProseSpan, ...]:
    by_id = {s.node_id: s for s in sections}
    children_map: dict[str, list[SectionNode]] = {s.node_id: [] for s in sections}
    for edge in edges:
        if edge.edge_kind == EdgeKind.CONTAINS_SECTION and edge.target_id in by_id:
            children_map[edge.source_id].append(by_id[edge.target_id])

    spans: list[SectionProseSpan] = []
    for sec in sections:
        if sec.subtype != "document_root":
            sec_start = body_starts.get(sec.node_id, sec.provenance_spans[0].start_byte)
            spans.extend(
                _collect_single_section_prose_spans(
                    raw_bytes,
                    sec,
                    children_map[sec.node_id],
                    breadcrumbs[sec.node_id],
                    sec_start,
                )
            )
    if spans:
        return tuple(spans)
    root = sections[0]
    return (
        SectionProseSpan(
            section_id=root.node_id,
            section_subtype=root.subtype,
            breadcrumb=breadcrumbs[root.node_id],
            start_byte=0,
            end_byte=len(raw_bytes),
        ),
    )


def _extract_bib_identifiers(cite_key: str, body: str) -> tuple[str, ...]:
    idents = list(extract_canonical_identifiers(body))
    for custom in _CUSTOM_TAG_ID_RE.findall(body):
        low = custom.lower()
        if low not in idents:
            idents.append(low)
    for rfc_num in _RFC_CITE_RE.findall(f"{cite_key} {body}"):
        tag = f"rfc:{rfc_num}"
        if tag not in idents:
            idents.append(tag)
    return tuple(idents[:16])


def _build_single_bib_entry(
    raw_bytes: bytes,
    ctx: _SectionDocCtx,
    cite_key: str,
    body: str,
) -> BibliographyWorkEntry:
    anchor = f"{cite_key} {body[:96]}".strip()
    try:
        s_byte, e_byte = resolve_anchor_utf8_span(raw_bytes, anchor)
    except ValueError:
        s_byte, e_byte = 0, min(len(raw_bytes), 64)
    idents = _extract_bib_identifiers(cite_key, body)
    ref_id = derive_graph_node_id(
        kind="referent",
        subtype="external_work",
        canonical_key=idents[0] if idents else f"bib:{cite_key}:{body[:48]}",
        doc_sha256=ctx.doc_sha256,
    )
    ref_node = ReferentNode(
        node_id=ref_id,
        doc_sha256=ctx.doc_sha256,
        subtype="external_work",
        canonical_name=f"{cite_key} {body[:80]}"[:200],
        identifiers=idents,
        provenance_spans=(
            ProvenanceSpan(
                artifact_uri=ctx.artifact_uri,
                artifact_sha256=ctx.doc_sha256,
                start_byte=s_byte,
                end_byte=e_byte,
            ),
        ),
    )
    return BibliographyWorkEntry(
        cite_key=cite_key,
        raw_entry=body[:256],
        identifiers=idents,
        referent_node=ref_node,
    )


def _extract_bibliography_entries(
    raw_bytes: bytes,
    text: str,
    ctx: _SectionDocCtx,
) -> tuple[BibliographyWorkEntry, ...]:
    normalized_lines = _HTML_TAG_STRIP_RE.sub(
        "",
        _HTML_BLOCK_BREAK_RE.sub("\n", text),
    ).splitlines()
    entries: list[BibliographyWorkEntry] = []
    seen_keys: set[str] = set()
    for line in normalized_lines:
        match = _BIB_LINE_RE.match(line)
        if match is None:
            continue
        cite_key, body = match.group(1).strip(), match.group(2).strip()
        if cite_key not in seen_keys and len(entries) < 128:
            seen_keys.add(cite_key)
            entries.append(_build_single_bib_entry(raw_bytes, ctx, cite_key, body))
    return tuple(entries)


def _extract_symbol_table(
    raw_bytes: bytes,
    text: str,
    ctx: _SectionDocCtx,
) -> DocumentSymbolTable:
    date_match = _ASSERTED_DATE_RE.search(text[:4000])
    asserted = (date_match.group(1) or date_match.group(2)) if date_match is not None else None
    terms: list[DefinedTermEntry] = []
    seen_terms: set[str] = set()
    for exp_raw, acr_raw in _ACRONYM_DEF_RE.findall(text):
        acr = acr_raw.strip()
        exp = " ".join(exp_raw.split()).strip()
        if acr not in seen_terms and len(exp) >= 4 and len(terms) < 128:
            seen_terms.add(acr)
            terms.append(DefinedTermEntry(term=acr, expansion=exp[:200]))

    actor_counts: dict[str, int] = {}
    for cand in _ORG_CANDIDATE_RE.findall(text):
        norm_cand = " ".join(cand.split())
        if len(norm_cand) >= 6:
            actor_counts[norm_cand] = actor_counts.get(norm_cand, 0) + 1
    recurring = tuple(
        name
        for name, cnt in sorted(actor_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt >= 2
    )[:32]
    bib_entries = _extract_bibliography_entries(raw_bytes, text, ctx)
    return DocumentSymbolTable(
        doc_sha256=ctx.doc_sha256,
        artifact_uri=ctx.artifact_uri,
        artifact_class=ctx.artifact_class,
        asserted_time=asserted,
        defined_terms=tuple(terms),
        recurring_actors=recurring,
        bibliography_entries=bib_entries,
    )


@jezz_callable
def segment_document_spine(
    stored_blob: BoundedBlobBytes,
    *,
    artifact_uri: ShortText,
    doc_sha256: Sha256HexStr,
    artifact_class: WireArtifactSourceClass | None = None,
    title_hint: ShortText = "Document Root",
) -> DocumentSpine:
    """Execute Pass 1 deterministic section segmentation and symbol-table extraction."""
    text = stored_blob.decode("utf-8")
    resolved_class = (
        ArtifactSourceClass(artifact_class)
        if artifact_class is not None
        else _infer_artifact_source_class(text)
    )
    ctx = _SectionDocCtx(
        doc_sha256=doc_sha256,
        artifact_uri=artifact_uri,
        artifact_class=resolved_class,
    )
    root_title, fm_start_byte, marks = _extract_root_title_and_marks(
        stored_blob,
        text,
        title_hint,
    )
    sections, sec_edges, breadcrumbs, body_starts = _assemble_section_hierarchy(
        stored_blob,
        ctx,
        root_title,
        fm_start_byte,
        marks,
    )
    prose_spans = _compute_uncovered_prose_spans(
        stored_blob,
        sections,
        sec_edges,
        breadcrumbs,
        body_starts,
    )
    sym_table = _extract_symbol_table(stored_blob, text, ctx)
    return DocumentSpine(
        doc_sha256=doc_sha256,
        artifact_uri=artifact_uri,
        root_section_id=sections[0].node_id,
        sections=tuple(sections),
        section_edges=tuple(sec_edges),
        prose_spans=prose_spans,
        symbol_table=sym_table,
    )
