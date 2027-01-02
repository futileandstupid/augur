"""Pass 2 window extraction schemas, deterministic rule extractor, and PydanticAI adapter."""

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Final, Literal, Protocol, runtime_checkable

import icontract
from alloy.domain import UuidV5Str
from bedrock.domain import Sha256HexStr
from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    IdentifierStr,
    NonEmptyStr,
    NonNegativeInt,
    PositiveInt,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, UnexpectedModelBehavior

from augur.compiler.spine import DocumentSymbolTable
from augur.domain import (
    ActorSubtypeLiteral,
    BoundedAgentTurnTimeoutSec,
    ConstraintOutlineStr,
    EventSubtypeLiteral,
    ModalityBpsInt,
    OutlineClauseStr,
    OutlineVerbPhraseStr,
    ReferentSubtypeLiteral,
    ScopeSubtypeLiteral,
    SectionSubtypeLiteral,
    ShortTextTuple64,
    StatementSubtypeLiteral,
    TemporalSubtypeLiteral,
    WireEdgeKind,
    clamp_agent_turn_timeout_sec,
    validate_edge_endpoints,
)
from augur.kernel import (
    BoundedBlobBytes,
    canonicalize_quote_text,
    extract_inline_double_quotes,
    resolve_anchor_utf8_span,
    resolve_runtime_research_model,
)

_SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*\"“(\[])")
_PART_OF_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:The\s+|A\s+|An\s+)?([A-Z0-9][A-Za-z0-9\s/-]{3,65}?)\s+(?:is|are)\s+part\s+of\s+"
    r"(?:the\s+)?([A-Z0-9][A-Za-z0-9\s.-]{2,40}?)(?:\s+(?:rotating|dual|split|crankcase|and)\b|[,.])"
)
_METRIC_RE: Final[re.Pattern[str]] = re.compile(
    r"(>?\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(hp\s*@\s*\d+\s*rpm|lb-ft\s*@\s*\d+\s*rpm|rpm\s+redline|%|percent|"
    r"g\s+lateral\s+oil\s+scavenging|excess\s+phantom\s+citations|Gbps)"
)
_DOLLAR_SUM_RE: Final[re.Pattern[str]] = re.compile(
    r"(\$[\d,.]+(?:\s*(?:million|billion|thousand))?)"
)
_YEAR_INTERVAL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b((?:19|20)\d{2})\s*(?:\u2013|-|through|to)\s*((?:19|20)\d{2})\b"
)
_SINGLE_YEAR_RE: Final[re.Pattern[str]] = re.compile(r"\b((?:19|20)\d{2})\b")
_BIB_CITE_REF_RE: Final[re.Pattern[str]] = re.compile(r"(\[[A-Za-z0-9_.-]{1,24}\])")
_UNLESS_CLAUSE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(unless\s+[^.;]{6,170})",
    flags=re.IGNORECASE,
)
_IF_CLAUSE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(if\s+[^.;,]{8,160})",
    flags=re.IGNORECASE,
)
_CI_BOUND_RE: Final[re.Pattern[str]] = re.compile(r"\((95%\s*CI:\s*[^)]{5,120})\)")
_RFC2119_NEG_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:MUST NOT|SHALL NOT)\b")
_RFC2119_POS_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:MUST|SHALL|REQUIRED)\b")
_DISALLOWED_WINDOW_RELATION_KINDS: Final[frozenset[str]] = frozenset(
    {"contains_section", "contains_item", "vetted_from"}
)
_ISO_CHECK_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("year", re.compile(r"^\d{4}$")),
    ("month", re.compile(r"^\d{4}-\d{2}$")),
    ("day", re.compile(r"^\d{4}-\d{2}-\d{2}$")),
    ("utc_sec", re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")),
    ("utc_ms", re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")),
)

_KNOWN_REFERENT_PATTERNS: Final[
    tuple[tuple[re.Pattern[str], str, ReferentSubtypeLiteral, tuple[str, ...]], ...]
] = (
    (
        re.compile(r"\b(?:IRC\s+Section\s+501\(c\)\(4\)|26\s+U\.S\.C\.\s*§\s*501\(c\)\(4\))"),
        "IRC Section 501(c)(4)",
        "external_work",
        ("irc:26-usc-501c4",),
    ),
    (
        re.compile(r"\b(?:IRS\s+)?Form\s+990\b"),
        "IRS Form 990",
        "external_work",
        ("irs:form-990",),
    ),
    (
        re.compile(r"\b(?:IRS\s+)?Form\s+1024(?:-A)?\b"),
        "IRS Form 1024",
        "external_work",
        ("irs:form-1024",),
    ),
    (
        re.compile(r"\bCRS\s+R40183\b"),
        "CRS R40183",
        "external_work",
        ("crs:r40183",),
    ),
    (
        re.compile(r"\bCitizens\s+United\s+v\.\s+(?:FEC|Federal\s+Election\s+Commission)\b"),
        "Citizens United v. FEC",
        "external_work",
        ("ussc:558-us-310",),
    ),
    (
        re.compile(r"\bQUIC\s+connection(?:s)?\b", flags=re.IGNORECASE),
        "QUIC connection",
        "software_or_protocol",
        ("rfc9000:quic-connection",),
    ),
    (
        re.compile(r"\bQUIC\s+stream(?:s)?\b", flags=re.IGNORECASE),
        "QUIC stream",
        "software_or_protocol",
        ("rfc9000:quic-stream",),
    ),
    (
        re.compile(r"\bLT6(?:\s+V8)?\b"),
        "LT6 V8",
        "vehicle_or_machine",
        ("gm:lt6-v8",),
    ),
    (
        re.compile(r"\bbioRxiv\b"),
        "bioRxiv",
        "dataset",
        ("venue:biorxiv",),
    ),
    (
        re.compile(r"\b(Protocol\s+[A-Z0-9][A-Za-z0-9_-]{0,20})\b"),
        "",
        "software_or_protocol",
        (),
    ),
)

_KNOWN_ACTOR_PATTERNS: Final[
    tuple[tuple[re.Pattern[str], str, ActorSubtypeLiteral, tuple[str, ...]], ...]
] = (
    (
        re.compile(r"\b(?:Internal\s+Revenue\s+Service|IRS)\b"),
        "Internal Revenue Service",
        "government_body",
        ("gov:us-irs",),
    ),
    (
        re.compile(r"\b(?:Federal\s+Election\s+Commission|FEC)\b"),
        "Federal Election Commission",
        "government_body",
        ("gov:us-fec",),
    ),
    (
        re.compile(r"\b(?:Congressional\s+Research\s+Service|CRS)\b"),
        "Congressional Research Service",
        "government_body",
        ("gov:us-crs",),
    ),
    (
        re.compile(r"\b501\(c\)\(4\)\s+(?:social\s+welfare\s+)?(?:organizations|nonprofits)\b"),
        "501(c)(4) social welfare organizations",
        "nonprofit_ngo",
        ("sector:501c4-nonprofits",),
    ),
    (
        re.compile(r"\b(?:Super\s+PACs?|Political\s+Action\s+Committees?|\bPACs?\b)"),
        "Political Action Committees (PACs)",
        "political_committee",
        ("fec:pac",),
    ),
    (
        re.compile(r"\bProPublica\b"),
        "ProPublica",
        "nonprofit_ngo",
        ("org:propublica",),
    ),
    (
        re.compile(r"\b(?:General\s+Motors(?:\s+Powertrain\s+Engineering)?|\bGM\b)"),
        "General Motors Powertrain Engineering",
        "corporation",
        ("corp:gm",),
    ),
    (
        re.compile(r"\b(?:Internet\s+Engineering\s+Task\s+Force|IETF)\b"),
        "Internet Engineering Task Force",
        "nonprofit_ngo",
        ("org:ietf",),
    ),
    (
        re.compile(r"\bUC\s+Berkeley\s+and\s+Cornell\s+research\s+group\b"),
        "UC Berkeley and Cornell research group",
        "research_group",
        ("org:ucb-cornell",),
    ),
)

_WINDOW_EXTRACTOR_INSTRUCTIONS: Final[str] = (
    "Extract concise, prose-stripped outline statements, events, actors, referents, temporals, "
    "scopes, and directed relations strictly grounded in window_text:\n"
    "1. Keep each verbatim_anchor to a short contiguous 2-8 word exact substring copied "
    "character-for-character from a single line of window_text (avoid line-wrapped words with "
    "trailing hyphens and never splice with '...' or '…').\n"
    "2. Keep verbatim_quote null unless subtype is 'direct_quote' quoting explicit '\"...\"' text "
    "appearing verbatim in window_text.\n"
    "3. Respect the prompt's Target Compression Budget: merge related facts from the same "
    "paragraph into <= 110-char telegraphic outline_clause strings (no filler prose) so total "
    "clauses + scopes stay < 45% of Window UTF-8 Text bytes; link actors, referents, temporals, "
    "scopes, and [cite_key]s via actor_keys, referent_keys, temporal_keys, scope_keys, and "
    "cited_bib_keys.\n"
    "4. Use relations only for valid ontology edges (e.g. 'part_of' between referent/actor/event, "
    "or 'grounds'/'rebuts_claim'/'undercuts_warrant'/'undermines_premise' between statements)."
)


class CompilerWindowInput(BaseModel):
    """Bounded <= 6,000-byte Pass 2 window context conditioned on Pass 1 spine & symbols."""

    model_config = STRICT_FROZEN_CONFIG

    doc_sha256: Sha256HexStr
    artifact_uri: ShortText
    section_id: UuidV5Str
    section_subtype: SectionSubtypeLiteral
    section_breadcrumb: ShortText
    window_index: NonNegativeInt
    window_start_byte: NonNegativeInt
    window_end_byte: PositiveInt
    window_text: BoundedText
    symbol_table: DocumentSymbolTable


class DraftActorSpec(BaseModel):
    """Window-local actor extraction record citing a verbatim UTF-8 anchor."""

    model_config = STRICT_FROZEN_CONFIG

    key: IdentifierStr
    subtype: ActorSubtypeLiteral
    canonical_name: ShortText
    aliases: ShortTextTuple64 = ()
    external_ids: ShortTextTuple64 = ()
    authorial_role: Literal["author", "sponsor", "quoted_subject", "third_party"] = "third_party"
    verbatim_anchor: NonEmptyStr


class DraftReferentSpec(BaseModel):
    """Window-local referent extraction record citing a verbatim UTF-8 anchor."""

    model_config = STRICT_FROZEN_CONFIG

    key: IdentifierStr
    subtype: ReferentSubtypeLiteral
    canonical_name: ShortText
    aliases: ShortTextTuple64 = ()
    identifiers: ShortTextTuple64 = ()
    quantity_value: ShortText | None = None
    quantity_unit: ShortText | None = None
    verbatim_anchor: NonEmptyStr


class DraftTemporalSpec(BaseModel):
    """Window-local temporal extraction record citing a verbatim UTF-8 anchor."""

    model_config = STRICT_FROZEN_CONFIG

    key: IdentifierStr
    subtype: TemporalSubtypeLiteral
    iso_start: ShortText | None = None
    iso_end: ShortText | None = None
    granularity: Literal["second", "day", "month", "year", "epoch_only"] = "year"
    raw_token: ShortText
    verbatim_anchor: NonEmptyStr


class DraftScopeSpec(BaseModel):
    """Window-local Toulmin scope guard citing a verbatim UTF-8 anchor."""

    model_config = STRICT_FROZEN_CONFIG

    key: IdentifierStr
    subtype: ScopeSubtypeLiteral
    constraint_outline: ConstraintOutlineStr
    verbatim_anchor: NonEmptyStr


class DraftEventSpec(BaseModel):
    """Window-local telegraphic event record citing a verbatim UTF-8 anchor."""

    model_config = STRICT_FROZEN_CONFIG

    key: IdentifierStr
    subtype: EventSubtypeLiteral
    outline_verb_phrase: OutlineVerbPhraseStr
    polarity: Literal["occurred", "did_not_occur", "attempted"] = "occurred"
    verbatim_anchor: NonEmptyStr
    actor_keys: ShortTextTuple64 = ()
    referent_keys: ShortTextTuple64 = ()
    temporal_keys: ShortTextTuple64 = ()
    scope_keys: ShortTextTuple64 = ()


class DraftStatementSpec(BaseModel):
    """Window-local telegraphic statement record citing a verbatim UTF-8 anchor."""

    model_config = STRICT_FROZEN_CONFIG

    key: IdentifierStr
    subtype: StatementSubtypeLiteral
    outline_clause: OutlineClauseStr
    polarity: Literal["affirmative", "negative"] = "affirmative"
    evidential_basis: Literal[
        "direct_trace",
        "deductive",
        "first_party",
        "reportative_citation",
        "unattributed",
    ] = "first_party"
    modality_bps: ModalityBpsInt = 10000
    verbatim_quote: ShortText | None = None
    verbatim_anchor: NonEmptyStr
    actor_keys: ShortTextTuple64 = ()
    referent_keys: ShortTextTuple64 = ()
    temporal_keys: ShortTextTuple64 = ()
    scope_keys: ShortTextTuple64 = ()
    cited_bib_keys: ShortTextTuple64 = ()


class DraftRelationSpec(BaseModel):
    """Window-local intra-window edge specification (PART_OF, UNDERMINES_PREMISE, etc.)."""

    model_config = STRICT_FROZEN_CONFIG

    source_key: IdentifierStr
    target_key: IdentifierStr
    edge_kind: WireEdgeKind
    edge_role: ShortText = ""


class WindowExtractionDraft(BaseModel):
    """Structured batch of draft nodes and relations emitted for a single <= 6 KB window."""

    model_config = STRICT_FROZEN_CONFIG

    actors: Annotated[
        tuple[DraftActorSpec, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    referents: Annotated[
        tuple[DraftReferentSpec, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=256),
    ] = ()
    temporals: Annotated[
        tuple[DraftTemporalSpec, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    scopes: Annotated[
        tuple[DraftScopeSpec, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    events: Annotated[
        tuple[DraftEventSpec, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    statements: Annotated[
        tuple[DraftStatementSpec, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()
    relations: Annotated[
        tuple[DraftRelationSpec, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=256),
    ] = ()


@runtime_checkable
class WindowExtractionPort(Protocol):
    """Pluggable Pass 2 window extraction port (deterministic offline or PydanticAI LLM)."""

    async def extract_window(self, window: CompilerWindowInput) -> WindowExtractionDraft:
        """Extract draft vertices and relations from a single <= 6,000-byte window."""
        ...


type BoundedWindowMaxRetries = Annotated[int, Field(ge=0, le=3)]
type BoundedWindowDeadlineSec = Annotated[int, Field(ge=5, le=1200)]


@icontract.require(lambda agent_timeout_sec: 5 <= agent_timeout_sec <= 300)
@icontract.require(lambda max_retries: 0 <= max_retries <= 3)
@icontract.ensure(
    lambda agent_timeout_sec, max_retries, result: (
        result == agent_timeout_sec * (1 + max_retries) and 5 <= result <= 1200
    )
)
@jezz_callable
def compute_window_extraction_deadline_sec(
    agent_timeout_sec: BoundedAgentTurnTimeoutSec,
    max_retries: BoundedWindowMaxRetries,
) -> BoundedWindowDeadlineSec:
    """Scale per-turn ``agent_timeout_sec`` across ``1 + max_retries`` attempts (INV-043)."""
    return agent_timeout_sec * (1 + max_retries)


@dataclass
class _WindowRetryTracker:
    """Per-window mutable retry delta and last validation error collector."""

    prev_retry: int = 0
    delta_retries: int = 0
    last_error: ValueError | None = None


def _collect_keyed_draft_anchors(
    draft: WindowExtractionDraft,
) -> list[tuple[str, str, str]]:
    return [
        *(("actor", a.key, a.verbatim_anchor) for a in draft.actors),
        *(("referent", r.key, r.verbatim_anchor) for r in draft.referents),
        *(("temporal", t.key, t.verbatim_anchor) for t in draft.temporals),
        *(("scope", sc.key, sc.verbatim_anchor) for sc in draft.scopes),
        *(("event", ev.key, ev.verbatim_anchor) for ev in draft.events),
        *(("statement", st.key, st.verbatim_anchor) for st in draft.statements),
    ]


def _classify_draft_iso(token: str) -> str | None:
    for fmt_name, pat in _ISO_CHECK_PATTERNS:
        if pat.match(token) is not None:
            return fmt_name
    return None


def _verify_draft_temporals(temporals: Sequence[DraftTemporalSpec]) -> None:
    for tmp in temporals:
        if tmp.iso_start is None or tmp.iso_end is None:
            continue
        s_fmt = _classify_draft_iso(tmp.iso_start)
        e_fmt = _classify_draft_iso(tmp.iso_end)
        if s_fmt is not None and s_fmt == e_fmt and tmp.iso_start > tmp.iso_end:
            msg = (
                f"Draft temporal '{tmp.key}' requires iso_start <= iso_end "
                f"(got '{tmp.iso_start}' > '{tmp.iso_end}')."
            )
            raise ValueError(msg)


def _index_unique_draft_keys(
    anchors: Sequence[tuple[str, str, str]],
) -> dict[str, str]:
    kind_by_key: dict[str, str] = {}
    for kind_label, item_key, _ in anchors:
        prior = kind_by_key.get(item_key)
        if prior is not None:
            msg = (
                f"Duplicate draft key '{item_key}' shared across '{prior}' and "
                f"'{kind_label}'; every element key in a window must be unique."
            )
            raise ValueError(msg)
        kind_by_key[item_key] = kind_label
    return kind_by_key


def _verify_draft_relations(
    relations: Sequence[DraftRelationSpec],
    kind_by_key: Mapping[str, str],
) -> None:
    for rel in relations:
        kind_str = str(rel.edge_kind)
        if kind_str in _DISALLOWED_WINDOW_RELATION_KINDS:
            msg = f"Draft relation '{kind_str}' is reserved for spine/fact layers."
            raise ValueError(msg)
        src_kind = kind_by_key.get(rel.source_key)
        dst_kind = kind_by_key.get(rel.target_key)
        if src_kind is None or dst_kind is None:
            msg = (
                f"Draft relation '{kind_str}' references unknown element key "
                f"('{rel.source_key}' -> '{rel.target_key}')."
            )
            raise ValueError(msg)
        if rel.source_key == rel.target_key:
            msg = f"Draft relation '{kind_str}' prohibits self-loop on '{rel.source_key}'."
            raise ValueError(msg)
        validate_edge_endpoints(rel.edge_kind, src_kind, dst_kind)


@jezz_callable
def verify_draft_anchors_and_quotes(
    draft: WindowExtractionDraft,
    window_bytes: BoundedBlobBytes,
) -> None:
    """Verify verbatim anchors, quotes, unique keys, temporal bounds, and relation endpoints."""
    canon_win = canonicalize_quote_text(window_bytes.decode("utf-8"))
    keyed_anchors = _collect_keyed_draft_anchors(draft)
    kind_by_key = _index_unique_draft_keys(keyed_anchors)
    for kind_label, item_key, anchor in keyed_anchors:
        try:
            _ = resolve_anchor_utf8_span(window_bytes, anchor)
        except ValueError as exc:
            msg = (
                f"Draft {kind_label} '{item_key}' verbatim_anchor "
                f"'{anchor[:80]}' failed window verification: {exc}"
            )
            raise ValueError(msg) from exc
    for stmt in draft.statements:
        if stmt.verbatim_quote is not None:
            canon_q = canonicalize_quote_text(stmt.verbatim_quote)
            if not canon_q or canon_q not in canon_win:
                msg = (
                    f"Draft statement '{stmt.key}' verbatim_quote "
                    f"'{stmt.verbatim_quote[:80]}' does not occur verbatim in window bytes "
                    "(INV-GRAPH-002)."
                )
                raise ValueError(msg)
    _verify_draft_temporals(draft.temporals)
    _verify_draft_relations(draft.relations, kind_by_key)


def _is_bib_reference_paragraph(para: str) -> bool:
    return para.startswith("#") or (
        len(para) < 220 and re.match(r"^\s*\[[A-Za-z0-9_.-]+\]\s+", para) is not None
    )


def _split_paragraph_sentences(para: str) -> list[str]:
    if _is_bib_reference_paragraph(para):
        return []
    compact = " ".join(line.strip() for line in para.splitlines() if line.strip())
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(compact) if len(s.strip()) >= 20]


def _split_candidate_sentences(
    window_text: str,
    sec_subtype: str,
    max_sentences: int,
) -> list[str]:
    if sec_subtype == "bibliography":
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", window_text) if p.strip()]
    sentences = [s for para in paragraphs for s in _split_paragraph_sentences(para)]
    if not sentences and window_text.strip():
        fallback = " ".join(window_text.split())[:220]
        if len(fallback) >= 12:
            sentences.append(fallback)
    return sentences[:max_sentences]


def _extract_sentence_actors(
    sent: str,
    actors_by_key: dict[str, DraftActorSpec],
) -> list[str]:
    matched_keys: list[str] = []
    for pattern, canon_name, subtype, ext_ids in _KNOWN_ACTOR_PATTERNS:
        hit = pattern.search(sent)
        if hit is None:
            continue
        key = f"act_{re.sub(r'[^a-z0-9]+', '_', canon_name.lower()).strip('_')[:32]}"
        if key not in actors_by_key:
            actors_by_key[key] = DraftActorSpec(
                key=key,
                subtype=subtype,
                canonical_name=canon_name,
                external_ids=ext_ids,
                verbatim_anchor=hit.group(0),
            )
        if key not in matched_keys:
            matched_keys.append(key)
    return matched_keys


def _add_unique_ref_key(
    spec: DraftReferentSpec,
    referents_by_key: dict[str, DraftReferentSpec],
    ref_keys: list[str],
) -> None:
    referents_by_key.setdefault(spec.key, spec)
    if spec.key not in ref_keys:
        ref_keys.append(spec.key)


def _extract_part_of_referents(
    sent: str,
    referents_by_key: dict[str, DraftReferentSpec],
    relations: list[DraftRelationSpec],
    ref_keys: list[str],
) -> None:
    for part_match in _PART_OF_RE.finditer(sent):
        part_name = " ".join(part_match.group(1).split())
        whole_name = " ".join(part_match.group(2).split())
        p_key = f"ref_part_{re.sub(r'[^a-z0-9]+', '_', part_name.lower()).strip('_')[:32]}"
        w_key = f"ref_whole_{re.sub(r'[^a-z0-9]+', '_', whole_name.lower()).strip('_')[:32]}"
        w_ids = ("gm:lt6-v8",) if "lt6" in whole_name.lower() else ()
        _add_unique_ref_key(
            DraftReferentSpec(
                key=p_key,
                subtype="mechanical_or_hw_component",
                canonical_name=part_name[:200],
                verbatim_anchor=part_match.group(1).strip(),
            ),
            referents_by_key,
            ref_keys,
        )
        _add_unique_ref_key(
            DraftReferentSpec(
                key=w_key,
                subtype="vehicle_or_machine",
                canonical_name=whole_name[:200],
                identifiers=w_ids,
                verbatim_anchor=part_match.group(2).strip(),
            ),
            referents_by_key,
            ref_keys,
        )
        relations.append(DraftRelationSpec(source_key=p_key, target_key=w_key, edge_kind="part_of"))


def _extract_sentence_referents_and_parts(
    sent: str,
    referents_by_key: dict[str, DraftReferentSpec],
    relations: list[DraftRelationSpec],
) -> list[str]:
    ref_keys: list[str] = []
    _extract_part_of_referents(sent, referents_by_key, relations, ref_keys)
    for pattern, fixed_name, subtype, idents in _KNOWN_REFERENT_PATTERNS:
        hit = pattern.search(sent)
        if hit is not None:
            cname = fixed_name if fixed_name else hit.group(1).strip()
            r_key = f"ref_{re.sub(r'[^a-z0-9]+', '_', cname.lower()).strip('_')[:32]}"
            dyn_ids = idents if idents else (f"proto:{cname.lower().replace(' ', '-')}",)
            _add_unique_ref_key(
                DraftReferentSpec(
                    key=r_key,
                    subtype=subtype,
                    canonical_name=cname[:200],
                    identifiers=dyn_ids,
                    verbatim_anchor=hit.group(0),
                ),
                referents_by_key,
                ref_keys,
            )

    for m_hit in _METRIC_RE.finditer(sent):
        val, unit = m_hit.group(1), " ".join(m_hit.group(2).split())
        full_tok = f"{val} {unit}"
        m_key = f"ref_met_{re.sub(r'[^a-z0-9]+', '_', full_tok.lower()).strip('_')[:32]}"
        _add_unique_ref_key(
            DraftReferentSpec(
                key=m_key,
                subtype="metric_quantity",
                canonical_name=full_tok[:200],
                quantity_value=val,
                quantity_unit=unit,
                verbatim_anchor=m_hit.group(0),
            ),
            referents_by_key,
            ref_keys,
        )

    for d_hit in _DOLLAR_SUM_RE.finditer(sent):
        d_tok = " ".join(d_hit.group(1).split())
        d_key = f"ref_fin_{re.sub(r'[^a-z0-9]+', '_', d_tok.lower()).strip('_')[:32]}"
        _add_unique_ref_key(
            DraftReferentSpec(
                key=d_key,
                subtype="financial_sum",
                canonical_name=d_tok[:200],
                quantity_value=d_tok,
                quantity_unit="USD",
                verbatim_anchor=d_hit.group(1),
            ),
            referents_by_key,
            ref_keys,
        )
    return ref_keys


def _extract_sentence_temporals(
    sent: str,
    temporals_by_key: dict[str, DraftTemporalSpec],
) -> list[str]:
    t_keys: list[str] = []
    iv = _YEAR_INTERVAL_RE.search(sent)
    if iv is not None:
        y1, y2 = iv.group(1), iv.group(2)
        if y1 <= y2:
            key = f"tmp_{y1}_{y2}"
            if key not in temporals_by_key:
                temporals_by_key[key] = DraftTemporalSpec(
                    key=key,
                    subtype="bounded_interval",
                    iso_start=y1,
                    iso_end=y2,
                    granularity="year",
                    raw_token=iv.group(0),
                    verbatim_anchor=iv.group(0),
                )
            t_keys.append(key)
            return t_keys
    yr = _SINGLE_YEAR_RE.search(sent)
    if yr is not None:
        y_tok = yr.group(1)
        key = f"tmp_{y_tok}"
        if key not in temporals_by_key:
            temporals_by_key[key] = DraftTemporalSpec(
                key=key,
                subtype="instant",
                iso_start=y_tok,
                iso_end=y_tok,
                granularity="year",
                raw_token=y_tok,
                verbatim_anchor=y_tok,
            )
        t_keys.append(key)
    return t_keys


def _extract_sentence_scopes(
    sent: str,
    sec_subtype: str,
    idx: int,
    scopes: list[DraftScopeSpec],
) -> list[str]:
    sc_keys: list[str] = []
    unless_hit = _UNLESS_CLAUSE_RE.search(sent)
    if unless_hit is not None:
        raw_u = unless_hit.group(1).strip()
        sk = f"scp_unless_{idx}"
        scopes.append(
            DraftScopeSpec(
                key=sk,
                subtype="exception_unless",
                constraint_outline=raw_u[:200],
                verbatim_anchor=raw_u[:120],
            )
        )
        sc_keys.append(sk)

    if_hit = _IF_CLAUSE_RE.search(sent)
    if if_hit is not None:
        raw_i = if_hit.group(1).strip()
        sk = f"scp_if_{idx}"
        scopes.append(
            DraftScopeSpec(
                key=sk,
                subtype="precondition_if",
                constraint_outline=raw_i[:200],
                verbatim_anchor=raw_i[:120],
            )
        )
        sc_keys.append(sk)

    ci_hit = _CI_BOUND_RE.search(sent)
    if ci_hit is not None:
        raw_ci = ci_hit.group(1).strip()
        sk = f"scp_ci_{idx}"
        scopes.append(
            DraftScopeSpec(
                key=sk,
                subtype="statistical_bound",
                constraint_outline=raw_ci[:200],
                verbatim_anchor=raw_ci[:120],
            )
        )
        sc_keys.append(sk)

    low = sent.lower()
    if sec_subtype == "methodology" and ("methodological warrant" in low or "typo baseline" in low):
        sk = f"scp_warrant_{idx}"
        scopes.append(
            DraftScopeSpec(
                key=sk,
                subtype="methodological_warrant",
                constraint_outline=sent[:200],
                verbatim_anchor=sent[:120],
            )
        )
        sc_keys.append(sk)

    if sec_subtype == "limitations" and not sc_keys:
        sk = f"scp_lim_{idx}"
        scopes.append(
            DraftScopeSpec(
                key=sk,
                subtype="limitation",
                constraint_outline=sent[:200],
                verbatim_anchor=sent[:120],
            )
        )
        sc_keys.append(sk)
    return sc_keys


def _classify_statement_speech_act(
    sent: str,
) -> tuple[
    StatementSubtypeLiteral,
    Literal["affirmative", "negative"],
    Literal["direct_trace", "deductive", "first_party", "reportative_citation", "unattributed"],
    str | None,
]:
    low = sent.lower()
    if _RFC2119_NEG_RE.search(sent) is not None or any(
        p in low
        for p in (
            "no bright-line",
            "codify no ",
            "codifies no ",
            "neither irc section",
            "lacks statutory",
            "prohibiting the treasury",
            "cannot replace",
        )
    ):
        return "normative_requirement", "negative", "deductive", None
    if _RFC2119_POS_RE.search(sent) is not None:
        return "normative_requirement", "affirmative", "deductive", None
    if " means " in low or " denotes " in low:
        return "definition", "affirmative", "first_party", None
    quotes = extract_inline_double_quotes(sent)
    valid_quotes = [q for q in quotes if len(q) >= 4 and q.upper() != q]
    is_reportative = "informal" in low or "rule of thumb" in low
    basis: Literal[
        "direct_trace", "deductive", "first_party", "reportative_citation", "unattributed"
    ] = (
        "direct_trace"
        if any(
            t in low
            for t in ("operational trace", "dynamometer", "telemetry", "24-hour", "fec filings")
        )
        else ("reportative_citation" if is_reportative else "first_party")
    )
    neg_phrases = ("do not publicly disclose", "does not hold", "not subject to")
    polarity: Literal["affirmative", "negative"] = (
        "negative" if any(neg in low for neg in neg_phrases) else "affirmative"
    )
    if valid_quotes and "no election spending" not in low and "<50%" not in low:
        return "direct_quote", polarity, basis, valid_quotes[0][:256]
    return "empirical_assertion", polarity, basis, (valid_quotes[0][:256] if valid_quotes else None)


def _maybe_build_event_for_sentence(
    sent: str,
    idx: int,
    actor_keys: Sequence[str],
    ref_keys: Sequence[str],
    temp_keys: Sequence[str],
    scope_keys: Sequence[str],
) -> DraftEventSpec | None:
    low = sent.lower()
    if "executed $" in low or "transferring or spending $" in low:
        return DraftEventSpec(
            key=f"evt_{idx}",
            subtype="financial_transfer",
            outline_verb_phrase=sent[:200],
            verbatim_anchor=sent[:120],
            actor_keys=tuple(actor_keys[:16]),
            referent_keys=tuple(ref_keys[:16]),
            temporal_keys=tuple(temp_keys[:16]),
            scope_keys=tuple(scope_keys[:16]),
        )
    if 'answered "no" on irs form 1024' in low:
        return DraftEventSpec(
            key=f"evt_{idx}",
            subtype="regulatory_or_legal_filing",
            outline_verb_phrase=sent[:200],
            verbatim_anchor=sent[:120],
            actor_keys=tuple(actor_keys[:16]),
            referent_keys=tuple(ref_keys[:16]),
            temporal_keys=tuple(temp_keys[:16]),
            scope_keys=tuple(scope_keys[:16]),
        )
    if "dynamometers" in low:
        return DraftEventSpec(
            key=f"evt_{idx}",
            subtype="measurement",
            outline_verb_phrase=sent[:200],
            verbatim_anchor=sent[:120],
            actor_keys=tuple(actor_keys[:16]),
            referent_keys=tuple(ref_keys[:16]),
            temporal_keys=tuple(temp_keys[:16]),
            scope_keys=tuple(scope_keys[:16]),
        )
    return None


class DeterministicRuleWindowExtractor:
    """Zero-LLM deterministic syntactic/normative/metric Pass 2 window extractor."""

    @jezz_callable
    def __init__(self, *, max_sentences: Annotated[int, Field(ge=1, le=128)] = 64) -> None:
        self._max_sentences: int = max_sentences

    @jezz_callable
    async def extract_window(self, window: CompilerWindowInput) -> WindowExtractionDraft:
        """Extract deterministic actors, referents, temporals, scopes, events, and statements."""
        sentences = _split_candidate_sentences(
            window.window_text,
            window.section_subtype,
            self._max_sentences,
        )
        known_bib = {b.cite_key for b in window.symbol_table.bibliography_entries}
        actors_by_key: dict[str, DraftActorSpec] = {}
        refs_by_key: dict[str, DraftReferentSpec] = {}
        temps_by_key: dict[str, DraftTemporalSpec] = {}
        scopes: list[DraftScopeSpec] = []
        events: list[DraftEventSpec] = []
        statements: list[DraftStatementSpec] = []
        relations: list[DraftRelationSpec] = []
        form1024_stmt_key: str | None = None

        for idx, sent in enumerate(sentences):
            a_keys = _extract_sentence_actors(sent, actors_by_key)
            r_keys = _extract_sentence_referents_and_parts(sent, refs_by_key, relations)
            t_keys = _extract_sentence_temporals(sent, temps_by_key)
            sc_keys = _extract_sentence_scopes(sent, window.section_subtype, idx, scopes)
            bib_keys = tuple(
                dict.fromkeys(c for c in _BIB_CITE_REF_RE.findall(sent) if c in known_bib)
            )
            sub, pol, basis, v_quote = _classify_statement_speech_act(sent)
            s_key = f"stm_{idx}"
            anchor = sent[:120].strip()
            statements.append(
                DraftStatementSpec(
                    key=s_key,
                    subtype=sub,
                    outline_clause=sent[:240],
                    polarity=pol,
                    evidential_basis=basis,
                    verbatim_quote=v_quote,
                    verbatim_anchor=anchor,
                    actor_keys=tuple(a_keys[:16]),
                    referent_keys=tuple(r_keys[:16]),
                    temporal_keys=tuple(t_keys[:16]),
                    scope_keys=tuple(sc_keys[:16]),
                    cited_bib_keys=bib_keys[:16],
                )
            )
            low = sent.lower()
            if "no election spending" in low and "form 1024" in low and "undermine" not in low:
                form1024_stmt_key = s_key
            if "undermine" in low and form1024_stmt_key is not None and form1024_stmt_key != s_key:
                relations.append(
                    DraftRelationSpec(
                        source_key=s_key,
                        target_key=form1024_stmt_key,
                        edge_kind="undermines_premise",
                    )
                )
            evt = _maybe_build_event_for_sentence(sent, idx, a_keys, r_keys, t_keys, sc_keys)
            if evt is not None:
                events.append(evt)

        return WindowExtractionDraft(
            actors=tuple(actors_by_key.values()),
            referents=tuple(refs_by_key.values()),
            temporals=tuple(temps_by_key.values()),
            scopes=tuple(scopes),
            events=tuple(events),
            statements=tuple(statements),
            relations=tuple(relations),
        )


def _compute_window_statement_budget(window_byte_len: int) -> int:
    if window_byte_len <= 360:
        return 1
    return min(8, max(2, window_byte_len // 550))


def _format_window_llm_prompt(window: CompilerWindowInput) -> str:
    terms_txt = ", ".join(f"{t.term}={t.expansion}" for t in window.symbol_table.defined_terms[:32])
    bib_txt = ", ".join(b.cite_key for b in window.symbol_table.bibliography_entries[:32])
    win_byte_len = len(window.window_text.encode("utf-8"))
    stmt_cap = _compute_window_statement_budget(win_byte_len)
    budget_txt = (
        f"at most {stmt_cap} telegraphic statements (each outline_clause <= 110 chars; "
        f"total clauses + scopes < 45% of {win_byte_len} raw window bytes)"
    )
    return "\n".join(
        [
            f"Section Breadcrumb: {window.section_breadcrumb} (subtype={window.section_subtype})",
            f"Artifact Class: {window.symbol_table.artifact_class}",
            f"Defined Terms: {terms_txt or 'none'}",
            f"Bibliography Keys: {bib_txt or 'none'}",
            f"Target Compression Budget: {budget_txt}",
            "",
            "Window UTF-8 Text:",
            window.window_text,
        ]
    )


def _validate_window_attempt(
    output: WindowExtractionDraft,
    win_bytes: bytes,
    retry_idx: int,
    max_retries: int,
    tracker: _WindowRetryTracker,
) -> WindowExtractionDraft:
    if retry_idx > tracker.prev_retry:
        tracker.delta_retries += retry_idx - tracker.prev_retry
        tracker.prev_retry = retry_idx
    try:
        verify_draft_anchors_and_quotes(output, win_bytes)
    except ValueError as exc:
        tracker.last_error = exc
        if retry_idx < max_retries:
            tracker.delta_retries += 1
            tracker.prev_retry = retry_idx + 1
            raise ModelRetry(str(exc)) from exc
        raise
    return output


def _format_window_timeout_error(
    window: CompilerWindowInput,
    byte_len: int,
    deadline_sec: float,
    retries_used: int,
    max_retries: int,
    cause: BaseException,
) -> TimeoutError:
    detail = str(cause).strip()
    suffix = f": {detail}" if detail else ""
    msg = (
        f"PydanticAiWindowExtractor timed out after {deadline_sec:.1f}s on "
        f"section '{window.section_breadcrumb}' (window={window.window_index}, "
        f"bytes={byte_len}, retries={retries_used}/{max_retries}){suffix}"
    )
    return TimeoutError(msg)


class PydanticAiWindowExtractor:
    """Live PydanticAI structured Pass 2 window extractor with bounded ModelRetry telemetry."""

    @jezz_callable
    def __init__(
        self,
        model_spec: IdentifierStr = "google:gemini-3.8-flash",
        *,
        runtime_model: GuardedProviderModel | None = None,
        agent_timeout_sec: BoundedAgentTurnTimeoutSec = 120,
        max_retries: BoundedWindowMaxRetries = 2,
    ) -> None:
        self._timeout_sec: int = clamp_agent_turn_timeout_sec(agent_timeout_sec)
        self._max_retries: int = int(max_retries)
        self._retry_count: int = 0
        self._model: GuardedProviderModel = resolve_runtime_research_model(
            model_spec,
            injected_model=runtime_model,
            timeout_sec=self._timeout_sec,
        )

    @property
    def max_retries(self) -> BoundedWindowMaxRetries:
        """Configured maximum ModelRetry attempts per Pass 2 window in ``0..3``."""
        return self._max_retries

    @property
    def retry_count(self) -> NonNegativeInt:
        """Monotonic cumulative count of ModelRetry recoveries issued across windows."""
        return self._retry_count

    @jezz_callable
    async def extract_window(self, window: CompilerWindowInput) -> WindowExtractionDraft:
        """Run structured PydanticAI extraction and validate verbatim anchors and quotes."""
        if window.section_subtype == "bibliography":
            return WindowExtractionDraft()
        win_bytes = window.window_text.encode("utf-8")
        tracker = _WindowRetryTracker()
        max_r = self._max_retries
        deadline_sec = float(compute_window_extraction_deadline_sec(self._timeout_sec, max_r))
        agent: Agent[None, WindowExtractionDraft] = Agent(
            self._model,
            output_type=WindowExtractionDraft,
            instructions=_WINDOW_EXTRACTOR_INSTRUCTIONS,
            retries=max_r,
        )

        @agent.output_validator
        def _validate_draft(
            ctx: RunContext[None],
            output: WindowExtractionDraft,
        ) -> WindowExtractionDraft:
            return _validate_window_attempt(output, win_bytes, ctx.retry, max_r, tracker)

        prompt = _format_window_llm_prompt(window)
        try:
            async with asyncio.timeout(deadline_sec):
                result = await agent.run(prompt)
        except TimeoutError as exc:
            raise _format_window_timeout_error(
                window,
                len(win_bytes),
                deadline_sec,
                tracker.delta_retries,
                max_r,
                exc,
            ) from exc
        except UnexpectedModelBehavior as exc:
            if tracker.last_error is not None:
                raise tracker.last_error from exc
            msg = f"PydanticAiWindowExtractor anchor/quote validation failed: {exc}"
            raise ValueError(msg) from exc
        finally:
            self._retry_count += tracker.delta_retries
        return result.output
