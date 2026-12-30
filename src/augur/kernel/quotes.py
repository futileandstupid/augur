"""Deterministic NFC/quote/whitespace UTF-8 anchor resolver and quote/identifier closure gates."""

import re
import unicodedata
import urllib.parse
from collections.abc import Mapping, Sequence
from typing import Annotated, Final

from jezz.guards import (
    BoundedText,
    InstanceGuard,
    LoopBudget,
    NonEmptyStr,
    NonNegativeInt,
    PositiveInt,
    ShortText,
    jezz_callable,
)
from pydantic import Field

from augur.domain import (
    ArchivedSourceMetadata,
    AttributionKind,
    ExternalCitationRef,
    SynthesizedClaim,
    UpstreamCitationStatus,
)

type BoundedBlobBytes = Annotated[bytes, Field(min_length=1, max_length=8_388_608)]
type ArtifactBlobMap = Annotated[Mapping[ShortText, BoundedBlobBytes], InstanceGuard(Mapping)]
type SourceMetadataSeq = Annotated[
    Sequence[ArchivedSourceMetadata],
    Field(max_length=256),
]

_MAX_CANONICAL_IDENTIFIERS: Final[int] = 512
_TRAILING_PROSE_PUNCT: Final[str] = ".,;:!?"
_QUOTE_FOLD_TABLE: Final[dict[int, str]] = {
    0x201C: '"',
    0x201D: '"',
    0x2018: "'",
    0x2019: "'",
}
_ELLIPSIS_SPLICE_RE: Final[re.Pattern[str]] = re.compile(
    r"\.{3,}|\u2026|\[\s*(?:\.{2,}|\u2026)\s*\]"
)
_INLINE_DOUBLE_QUOTE_RE: Final[re.Pattern[str]] = re.compile(
    r'[\u201c"]([^\u201c\u201d"]+)[\u201d"]'
)
_WHITESPACE_RUN_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_HTTP_URL_EXTRACT_RE: Final[re.Pattern[str]] = re.compile(
    r"https?://[^\s<>\"')\]]+",
    flags=re.IGNORECASE,
)
_DOI_EXTRACT_RE: Final[re.Pattern[str]] = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>)\]]+")
_ARXIV_EXTRACT_RE: Final[re.Pattern[str]] = re.compile(
    r"\barXiv:(\d{4}\.\d{4,5})(?:v\d+)?\b",
    flags=re.IGNORECASE,
)
_ARXIV_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"^/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$",
    flags=re.IGNORECASE,
)
_SECONDARY_MARKER_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:according to|as cited (?:in|by)|as quoted (?:in|by)|"
    r"as reported (?:in|by)|quoted in|cited in|second-?hand)\b",
    flags=re.IGNORECASE,
)


@jezz_callable
def canonicalize_quote_text(raw_text: BoundedText) -> BoundedText:
    """Apply NFC normalization, fold typographic quotes, and collapse contiguous whitespace."""
    nfc_folded = unicodedata.normalize("NFC", raw_text).translate(_QUOTE_FOLD_TABLE)
    return _WHITESPACE_RUN_RE.sub(" ", nfc_folded).strip(" ")[:65_536]


def _validate_non_ellipsis_anchor(anchor: str) -> str:
    if _ELLIPSIS_SPLICE_RE.search(anchor) is not None:
        msg = (
            f"Wildcard or ellipsis splicing prohibited inside single anchor "
            f"'{anchor[:80]}'; emit separate anchors instead (INV-QUOTE-001)."
        )
        raise ValueError(msg)
    canon = canonicalize_quote_text(anchor)
    if not canon:
        msg = "Anchor must contain at least one non-whitespace character (INV-QUOTE-001)."
        raise ValueError(msg)
    return canon


def _is_nfc_cluster_continuation(ch: str) -> bool:
    code = ord(ch)
    return unicodedata.combining(ch) != 0 or (0x1160 <= code <= 0x11FF)


def _compute_raw_char_byte_bounds(
    raw_text: str,
    base_byte_offset: int,
) -> tuple[list[int], list[int]]:
    starts: list[int] = []
    ends: list[int] = []
    cursor = base_byte_offset
    for ch in raw_text:
        starts.append(cursor)
        cursor += len(ch.encode("utf-8"))
        ends.append(cursor)
    return starts, ends


def _append_cluster_nfc_spans(
    cluster: str,
    starts: Sequence[int],
    ends: Sequence[int],
    c_start: int,
    c_end: int,
    out: list[tuple[str, int, int]],
) -> None:
    nfc_str = unicodedata.normalize("NFC", cluster)
    if nfc_str == cluster:
        for offset, ch in enumerate(nfc_str):
            out.append(
                (
                    _QUOTE_FOLD_TABLE.get(ord(ch), ch),
                    starts[c_start + offset],
                    ends[c_start + offset],
                )
            )
        return
    b_start, b_end = starts[c_start], ends[c_end - 1]
    for ch in nfc_str:
        out.append((_QUOTE_FOLD_TABLE.get(ord(ch), ch), b_start, b_end))


def _advance_nfc_cluster_end(raw_text: str, start_idx: int) -> int:
    total = len(raw_text)
    end_idx = start_idx + 1
    budget = LoopBudget(max_steps=(total - start_idx) + 2)
    while end_idx < total:
        budget.tick()
        if _is_nfc_cluster_continuation(raw_text[end_idx]):
            end_idx += 1
            continue
        left_nfc = unicodedata.normalize("NFC", raw_text[start_idx:end_idx])
        right_nfc = unicodedata.normalize("NFC", raw_text[end_idx])
        joined_nfc = unicodedata.normalize("NFC", raw_text[start_idx : end_idx + 1])
        if left_nfc + right_nfc != joined_nfc:
            end_idx += 1
            continue
        break
    return end_idx


def _build_nfc_folded_char_spans(
    raw_text: str,
    base_byte_offset: int,
) -> list[tuple[str, int, int]]:
    starts, ends = _compute_raw_char_byte_bounds(raw_text, base_byte_offset)
    out: list[tuple[str, int, int]] = []
    idx = 0
    total = len(raw_text)
    budget = LoopBudget(max_steps=total + 4)
    while idx < total:
        budget.tick()
        end_idx = _advance_nfc_cluster_end(raw_text, idx)
        _append_cluster_nfc_spans(raw_text[idx:end_idx], starts, ends, idx, end_idx, out)
        idx = end_idx
    return out


def _collapse_whitespace_char_spans(
    nfc_spans: Sequence[tuple[str, int, int]],
) -> tuple[str, list[int], list[int]]:
    chars: list[str] = []
    b_starts: list[int] = []
    b_ends: list[int] = []
    for ch, s_byte, e_byte in nfc_spans:
        if ch.isspace():
            if chars and chars[-1] == " ":
                b_ends[-1] = e_byte
            else:
                chars.append(" ")
                b_starts.append(s_byte)
                b_ends.append(e_byte)
        else:
            chars.append(ch)
            b_starts.append(s_byte)
            b_ends.append(e_byte)
    return "".join(chars), b_starts, b_ends


@jezz_callable
def resolve_anchor_utf8_span(
    stored_blob: BoundedBlobBytes,
    anchor: NonEmptyStr,
    *,
    window_start_byte: NonNegativeInt = 0,
    window_end_byte: NonNegativeInt | None = None,
) -> tuple[NonNegativeInt, PositiveInt]:
    """Resolve ``anchor`` to raw UTF-8 ``[start_byte, end_byte)`` offsets in ``stored_blob``."""
    canon_anchor = _validate_non_ellipsis_anchor(anchor)
    eff_end = (
        len(stored_blob) if window_end_byte is None else min(len(stored_blob), window_end_byte)
    )
    if window_start_byte >= eff_end:
        msg = "Empty stored_blob byte window for anchor resolution (INV-QUOTE-001)."
        raise ValueError(msg)
    raw_slice = stored_blob[window_start_byte:eff_end].decode("utf-8")
    canon_blob, b_starts, b_ends = _collapse_whitespace_char_spans(
        _build_nfc_folded_char_spans(raw_slice, window_start_byte)
    )
    search_from = 0
    budget = LoopBudget(max_steps=len(canon_blob) + 4)
    while search_from <= len(canon_blob):
        budget.tick()
        pos = canon_blob.find(canon_anchor, search_from)
        if pos < 0:
            break
        end_pos = pos + len(canon_anchor)
        if end_pos < len(canon_blob) and unicodedata.combining(canon_blob[end_pos]) != 0:
            search_from = pos + 1
            continue
        res_start, res_end = b_starts[pos], b_ends[end_pos - 1]
        sliced = stored_blob[res_start:res_end].decode("utf-8")
        if canonicalize_quote_text(sliced) == canon_anchor:
            return res_start, res_end
        search_from = pos + 1
    msg = f"Verbatim anchor not found in archived passage: '{anchor[:96]}' (INV-QUOTE-001)."
    raise ValueError(msg)


@jezz_callable
def extract_inline_double_quotes(statement: NonEmptyStr) -> tuple[NonEmptyStr, ...]:
    """Extract all inline double-quoted substrings (``\"...\"`` / ``“...”``) from ``statement``."""
    extracted: list[str] = []
    for match in _INLINE_DOUBLE_QUOTE_RE.finditer(statement):
        candidate = match.group(1).strip()
        if candidate:
            extracted.append(candidate[:8192])
    return tuple(extracted[:128])


def _collect_canonical_claim_span_slices(
    claim: SynthesizedClaim,
    blobs_by_uri: Mapping[str, bytes],
) -> list[str]:
    slices: list[str] = []
    for span in claim.provenance_spans:
        blob = blobs_by_uri.get(span.artifact_uri)
        if blob is None:
            msg = f"Claim '{claim.claim_id}' cites unloaded blob '{span.artifact_uri}'."
            raise ValueError(msg)
        if span.end_byte > len(blob):
            msg = f"Claim '{claim.claim_id}' span end_byte exceeds blob size."
            raise ValueError(msg)
        raw_excerpt = blob[span.start_byte : span.end_byte].decode("utf-8")
        slices.append(canonicalize_quote_text(raw_excerpt))
    return slices


@jezz_callable
def verify_claim_verbatim_quotes(
    claim: SynthesizedClaim,
    blobs_by_uri: ArtifactBlobMap,
) -> None:
    """Verify inline quotations and ``verbatim_quotes`` occur verbatim in cited provenance spans."""
    required_quotes = (*extract_inline_double_quotes(claim.statement), *claim.verbatim_quotes)
    if not required_quotes:
        return
    canon_slices = _collect_canonical_claim_span_slices(claim, blobs_by_uri)
    for raw_quote in required_quotes:
        if _ELLIPSIS_SPLICE_RE.search(raw_quote) is not None:
            msg = (
                f"Ellipsis-spliced direct quotation '{raw_quote[:80]}' prohibited in "
                f"claim '{claim.claim_id}' (INV-QUOTE-002)."
            )
            raise ValueError(msg)
        canon_q = canonicalize_quote_text(raw_quote)
        if not canon_q or not any(canon_q in sl for sl in canon_slices):
            msg = (
                f"Direct quotation '{raw_quote[:96]}' in claim '{claim.claim_id}' does not "
                "match any cited ProvenanceSpan byte slice (INV-QUOTE-002)."
            )
            raise ValueError(msg)


def _normalize_http_url_ident(raw_url: str) -> tuple[str | None, str | None]:
    cleaned = raw_url.strip().rstrip(_TRAILING_PROSE_PUNCT)
    parts = urllib.parse.urlsplit(cleaned)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    if scheme not in {"http", "https"} or not netloc:
        return None, None
    norm_url = urllib.parse.urlunsplit((scheme, netloc, parts.path, parts.query, ""))[:1024]
    arxiv_extra: str | None = None
    if netloc in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
        path_match = _ARXIV_PATH_RE.match(parts.path)
        if path_match is not None:
            arxiv_extra = f"arxiv:{path_match.group(1)}"
    return norm_url, arxiv_extra


def _normalize_doi_ident(raw_doi: str) -> str | None:
    cleaned = raw_doi.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:", "DOI:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned.removeprefix(prefix)
            break
    matched = _DOI_EXTRACT_RE.search(cleaned)
    if matched is None:
        return None
    trimmed = matched.group(0).rstrip(_TRAILING_PROSE_PUNCT + ")];'\"")
    return f"doi:{trimmed.lower()}"[:1024] if trimmed else None


def _normalize_arxiv_ident(raw_arxiv: str) -> str | None:
    cleaned = raw_arxiv.strip()
    if not cleaned.lower().startswith("arxiv:"):
        cleaned = f"arXiv:{cleaned}"
    matched = _ARXIV_EXTRACT_RE.search(cleaned)
    return f"arxiv:{matched.group(1)}" if matched is not None else None


def _push_unique_ident(
    candidate: str | None,
    ordered: list[str],
    seen: set[str],
) -> None:
    if candidate and candidate not in seen and len(ordered) < _MAX_CANONICAL_IDENTIFIERS:
        seen.add(candidate)
        ordered.append(candidate)


@jezz_callable
def extract_canonical_identifiers(
    text: BoundedText,
    *,
    source_url: ShortText | None = None,
) -> tuple[ShortText, ...]:
    """Extract canonicalized ``https?://`` URLs, ``doi:...``, and ``arxiv:...`` identifiers."""
    ordered: list[str] = []
    seen: set[str] = set()
    if source_url is not None:
        norm_src, src_arxiv = _normalize_http_url_ident(source_url)
        _push_unique_ident(norm_src, ordered, seen)
        _push_unique_ident(src_arxiv, ordered, seen)
        _push_unique_ident(_normalize_doi_ident(source_url), ordered, seen)
    for raw_url in _HTTP_URL_EXTRACT_RE.findall(text):
        norm_u, url_arxiv = _normalize_http_url_ident(raw_url)
        _push_unique_ident(norm_u, ordered, seen)
        _push_unique_ident(url_arxiv, ordered, seen)
    for raw_doi in _DOI_EXTRACT_RE.findall(text):
        _push_unique_ident(_normalize_doi_ident(raw_doi), ordered, seen)
    for arxiv_digits in _ARXIV_EXTRACT_RE.findall(text):
        _push_unique_ident(f"arxiv:{arxiv_digits}", ordered, seen)
    return tuple(ordered)


def _expand_canonical_identifier_equivalents(base_ids: set[str]) -> set[str]:
    expanded = set(base_ids)
    for ident in list(base_ids):
        if ident.startswith("doi:"):
            suffix = ident.removeprefix("doi:")
            expanded.add(f"https://doi.org/{suffix}")
            expanded.add(f"https://dx.doi.org/{suffix}")
        elif ident.startswith("arxiv:"):
            aid = ident.removeprefix("arxiv:")
            expanded.add(f"https://arxiv.org/abs/{aid}")
            expanded.add(f"https://arxiv.org/pdf/{aid}")
    return expanded


def _extract_single_ref_identifiers(ref: ExternalCitationRef, found: set[str]) -> None:
    if ref.url is not None:
        norm_u, u_arxiv = _normalize_http_url_ident(ref.url)
        if norm_u:
            found.add(norm_u)
        if u_arxiv:
            found.add(u_arxiv)
    if ref.doi is not None and (norm_d := _normalize_doi_ident(ref.doi)) is not None:
        found.add(norm_d)
    if ref.arxiv_id is not None and (norm_a := _normalize_arxiv_ident(ref.arxiv_id)) is not None:
        found.add(norm_a)


def _collect_verified_external_ref_identifiers(claim: SynthesizedClaim) -> set[str]:
    verified_statuses = {
        UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT,
        UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY,
        UpstreamCitationStatus.VERIFIED_METADATA_ONLY,
    }
    found: set[str] = set()
    for ref in claim.cited_external_refs:
        if ref.status in verified_statuses:
            _extract_single_ref_identifiers(ref, found)
    return found


def _build_claim_allowed_identifier_closure(
    claim: SynthesizedClaim,
    source_metadata: Sequence[ArchivedSourceMetadata],
    blobs_by_uri: Mapping[str, bytes] | None,
) -> set[str]:
    cited_uris = {span.artifact_uri for span in claim.provenance_spans}
    allowed: set[str] = set()
    for meta in source_metadata:
        if meta.artifact_uri not in cited_uris:
            continue
        norm_src, src_arxiv = _normalize_http_url_ident(meta.source_url)
        if norm_src:
            allowed.add(norm_src)
        if src_arxiv:
            allowed.add(src_arxiv)
        allowed.update(meta.canonical_identifiers)
    if blobs_by_uri is not None:
        for uri in cited_uris:
            blob = blobs_by_uri.get(uri)
            if blob is not None:
                decoded = blob.decode("utf-8", errors="replace")[:65_536]
                allowed.update(extract_canonical_identifiers(decoded))
    allowed.update(_collect_verified_external_ref_identifiers(claim))
    return _expand_canonical_identifier_equivalents(allowed)


@jezz_callable
def verify_claim_identifier_closure(
    claim: SynthesizedClaim,
    source_metadata: SourceMetadataSeq,
    blobs_by_uri: ArtifactBlobMap | None = None,
) -> None:
    """Verify inline URLs, DOIs, and arXiv IDs in ``claim.statement`` belong to cited closure."""
    inline_ids = extract_canonical_identifiers(claim.statement)
    if not inline_ids:
        return
    allowed = _build_claim_allowed_identifier_closure(claim, source_metadata, blobs_by_uri)
    escaped = [ident for ident in inline_ids if ident not in allowed]
    if escaped:
        msg = (
            f"SynthesizedClaim '{claim.claim_id}' contains unverified inline identifier(s) "
            f"{escaped[:4]} outside cited source closure (INV-CITE-003)."
        )
        raise ValueError(msg)


@jezz_callable
def is_secondary_direct_quote_claim(claim: SynthesizedClaim) -> bool:
    """Return True iff ``claim`` has direct quotations under secondary or external attribution."""
    has_direct_quote = bool(claim.verbatim_quotes or extract_inline_double_quotes(claim.statement))
    if not has_direct_quote:
        return False
    return (
        claim.attribution_kind == AttributionKind.SECONDARY_HEARSAY
        or bool(claim.cited_external_refs)
        or _SECONDARY_MARKER_RE.search(claim.statement) is not None
    )


@jezz_callable
def has_verified_primary_or_abstract_claim_span(claim: SynthesizedClaim) -> bool:
    """Return True iff claim cites a verified primary or abstract span without phantom refs."""
    if any(
        r.status == UpstreamCitationStatus.PHANTOM_OR_MISQUOTED for r in claim.cited_external_refs
    ):
        return False
    verified_shas = {
        ref.resolved_artifact_uri: ref.resolved_artifact_sha256
        for ref in claim.cited_external_refs
        if ref.status
        in {
            UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT,
            UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY,
        }
        and ref.resolved_artifact_uri is not None
        and ref.resolved_artifact_sha256 is not None
    }
    return any(
        verified_shas.get(sp.artifact_uri) == sp.artifact_sha256 for sp in claim.provenance_spans
    )
