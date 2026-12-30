"""Pure OpenAPI v2 wire, header, YAML-frontmatter, and Alloy helpers for CapacitiesConnector."""

import asyncio
import json
import re
import urllib.parse
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, ClassVar, Final, Literal, TypedDict

import httpx
from alloy.domain import (
    AlloyFieldMeta,
    CoreRecord,
    UtcIsoTimestampStr,
    ValidatedCoreEnvelope,
    compile_dataset_contract,
    encode_jcs_arbitrary,
    frame_raw_wire,
    ingest_wire_with_model,
)
from bedrock.domain import (
    CredentialVaultUriRef,
    OperationalStatePort,
    compute_sha256_hex,
)
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    BoundedText,
    IdentifierStr,
    InstanceGuard,
    ShortText,
    jezz_callable,
)
from jezz.secrets import GuardedSecretProvider, SecretProviderPort
from pydantic import BaseModel, BeforeValidator, Field, TypeAdapter

from augur.domain import (
    BoundedHttpTimeoutSec,
    EpistemicDossier,
    HttpUrlStr,
    SynthesizedClaim,
    clamp_http_timeout_sec,
    select_projectable_claims,
)

_MIN_DOSSIER_WIRE_CHARS: Final[int] = 2
_MAX_DOSSIER_WIRE_CHARS: Final[int] = 262_144


def _coerce_wire_dossier_mapping(raw_value: object) -> object:
    if isinstance(raw_value, EpistemicDossier) or not isinstance(raw_value, Mapping):
        return raw_value
    try:
        encoded = json.dumps(dict(raw_value), allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        msg = f"Invalid EpistemicDossier mapping payload: {exc}"
        raise ValueError(msg) from exc
    if len(encoded) > _MAX_DOSSIER_WIRE_CHARS:
        msg = (
            f"Serialized EpistemicDossier payload ({len(encoded)} chars) exceeds "
            f"maximum wire bound ({_MAX_DOSSIER_WIRE_CHARS} chars) (INV-028)."
        )
        raise ValueError(msg)
    return EpistemicDossier.model_validate_json(encoded)


type _JsonScalar = str | int | float | bool | None
type CapacitiesJsonValue = _JsonScalar | list[CapacitiesJsonValue] | dict[str, CapacitiesJsonValue]
type CapacitiesJsonMap = dict[str, CapacitiesJsonValue]
type GuardedStateStore = Annotated[OperationalStatePort, InstanceGuard(OperationalStatePort)]
type GuardedAsyncHttpClient = Annotated[httpx.AsyncClient, InstanceGuard(httpx.AsyncClient)]
type BoundedSearchLimit = Annotated[int, Field(ge=1, le=100)]
type ObjectIdBatch = Annotated[Sequence[IdentifierStr], Field(min_length=1, max_length=25)]
type DossierWireJson = Annotated[
    str,
    Field(min_length=_MIN_DOSSIER_WIRE_CHARS, max_length=_MAX_DOSSIER_WIRE_CHARS),
]
type DossierWirePayload = Annotated[
    EpistemicDossier | DossierWireJson,
    BeforeValidator(_coerce_wire_dossier_mapping),
]
type BoundedQueryParams = Annotated[Mapping[ShortText, ShortText], Field(max_length=32)]

DEFAULT_CAPACITIES_API_VERSION: Final[str] = "1.0.0"
DEFAULT_INGEST_RANGE_FROM: Final[str] = "1970-01-01T00:00:00.000Z"
INGEST_WATERMARK_NAMESPACE: Final[str] = "capacities_v2_ingest_watermarks"
PUBLISH_STATE_NAMESPACE: Final[str] = "capacities_v2_draft_watermarks"
SECRET_AUDIT_REASON: Final[str] = "augur Capacities REST API 2.0 host bearer resolution"
DEFAULT_INGEST_TIMESTAMP: Final[str] = "2026-12-15T00:00:00.000Z"

_JSON_MAP_ADAPTER: Final[TypeAdapter[CapacitiesJsonMap]] = TypeAdapter(CapacitiesJsonMap)
_SLUG_CLEAN_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_-]+")
_ISO_DATE_RE: Final[re.Pattern[str]] = re.compile(r"^\d{4}-\d{2}-\d{2}(?:T00:00:00(?:\.000)?Z)?$")


class CapacitiesDraftMode(StrEnum):
    """Non-destructive Capacities v2 draft publication target mode (INV-007, INV-025)."""

    MARKDOWN_OBJECT = "markdown_object"
    DAILY_NOTE_APPEND = "daily_note_append"


class CapacitiesObjectRecord(CoreRecord):
    """Canonical Alloy CoreRecord for normalized Capacities REST API 2.0 objects."""

    __event_source__: ClassVar[str] = "capacities_v2"
    __event_discriminator__: ClassVar[str] = "object_snapshot"
    __schema_version__: ClassVar[str] = "1-0-0"

    space_id: Annotated[
        IdentifierStr,
        AlloyFieldMeta(correlation_namespace="capacities_space"),
    ]
    object_id: Annotated[
        IdentifierStr,
        AlloyFieldMeta(correlation_namespace="capacities_object"),
    ]
    structure_type: IdentifierStr
    title: ShortText
    markdown_excerpt: BoundedText = ""


_CAPACITIES_CONTRACT: Final = compile_dataset_contract(CapacitiesObjectRecord)


class CapacitiesConfigExtras(TypedDict, total=False):
    """Optional keyword arguments accepted by ``CapacitiesConnectorConfig.from_unclamped``."""

    connector_id: IdentifierStr
    default_search_term: ShortText
    api_version: ShortText
    default_structure_id: IdentifierStr | None
    default_range_from: UtcIsoTimestampStr


class CapacitiesEndpointSpec(BaseModel):
    """Immutable HTTP origin, timeout, API version, and vault credential reference."""

    model_config = STRICT_FROZEN_CONFIG

    base_url: HttpUrlStr = "https://api.capacities.io"
    timeout_sec: BoundedHttpTimeoutSec = 15
    api_version: ShortText = DEFAULT_CAPACITIES_API_VERSION
    credential_ref: CredentialVaultUriRef


class CapacitiesWireCtx(BaseModel):
    """Frozen transport context keeping wire dispatch arity within JBC-COG-002."""

    model_config = STRICT_FROZEN_CONFIG

    endpoint: CapacitiesEndpointSpec
    secret_provider: GuardedSecretProvider = Field(repr=False)
    http_client: GuardedAsyncHttpClient | None = None


@jezz_callable
def parse_dossier_wire_payload(payload: DossierWirePayload) -> EpistemicDossier:
    """Normalize an ``EpistemicDossier`` or UTF-8 JSON wire payload (INV-028)."""
    if isinstance(payload, EpistemicDossier):
        return payload
    return EpistemicDossier.model_validate_json(payload)


@jezz_callable
def is_valid_object_id_segment(raw_id: ShortText) -> bool:
    """Return True iff ``raw_id`` is a single non-dot, printable URL identifier."""
    if not raw_id or raw_id != raw_id.strip():
        return False
    if raw_id in {".", ".."} or "/" in raw_id or "\\" in raw_id:
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_id):
        return False
    unquoted = urllib.parse.unquote(raw_id)
    if unquoted in {".", ".."} or "/" in unquoted or "\\" in unquoted:
        return False
    return not any(ord(ch) < 32 or ord(ch) == 127 for ch in unquoted)


@jezz_callable
def validate_and_quote_object_id(raw_id: IdentifierStr) -> ShortText:
    """Validate single-segment ``raw_id`` and return percent-encoded form."""
    if not is_valid_object_id_segment(raw_id):
        msg = f"Invalid Capacities object_id '{raw_id}': expected single non-dot URL path segment."
        raise ValueError(msg)
    return urllib.parse.quote(raw_id, safe="")


def _validate_base_origin(base_url: str, *, allow_insecure_client: bool) -> httpx.URL:
    base = httpx.URL(base_url.strip())
    allowed_schemes = {"https", "http"} if allow_insecure_client else {"https"}
    if base.scheme not in allowed_schemes or not base.host:
        msg = (
            "CapacitiesConnector requires an https:// base_url (unless an explicit "
            f"http_client is injected), got '{base_url}'."
        )
        raise ValueError(msg)
    if base.username or base.password:
        msg = "CapacitiesConnector base_url forbids embedded userinfo credentials."
        raise ValueError(msg)
    return base


def _build_endpoint_url(
    base_url: str,
    endpoint_path: str,
    query_params: Mapping[str, str] | None = None,
    *,
    allow_insecure_client: bool = False,
) -> httpx.URL:
    base = _validate_base_origin(base_url, allow_insecure_client=allow_insecure_client)
    if (
        not endpoint_path.startswith("/")
        or endpoint_path.startswith("//")
        or "\\" in endpoint_path
        or "?" in endpoint_path
        or "#" in endpoint_path
    ):
        msg = f"Invalid Capacities endpoint path '{endpoint_path}'."
        raise ValueError(msg)
    segments = [seg for seg in endpoint_path.split("/") if seg]
    if any(seg in {".", ".."} for seg in segments):
        msg = f"Dot-segment path traversal prohibited in endpoint path '{endpoint_path}'."
        raise ValueError(msg)
    joined = f"{str(base).rstrip('/')}/{endpoint_path.lstrip('/')}"
    url = httpx.URL(joined)
    merged = url.copy_merge_params(query_params) if query_params else url
    if (merged.scheme, merged.host, merged.port) != (base.scheme, base.host, base.port):
        msg = f"Endpoint URL '{merged}' escaped configured Capacities origin '{base}'."
        raise ValueError(msg)
    return merged


def _build_bearer_headers(
    endpoint: CapacitiesEndpointSpec,
    secret_provider: SecretProviderPort,
    *,
    idempotency_key: str | None = None,
) -> dict[str, str]:
    resolved_cred = secret_provider.resolve_uri(
        endpoint.credential_ref.uri,
        reason=SECRET_AUDIT_REASON,
    )
    headers: dict[str, str] = {
        "Authorization": f"Bearer {resolved_cred.get_secret_value()}",
        "Accept": "application/json",
        "X-Capacities-Api-Version": endpoint.api_version,
    }
    if idempotency_key is not None and idempotency_key.strip():
        headers["Idempotency-Key"] = idempotency_key.strip()[:255]
    return headers


async def _send_request_with_client(
    client: httpx.AsyncClient,
    method: Literal["GET", "POST", "PATCH"],
    target_url: httpx.URL,
    headers: Mapping[str, str],
    timeout_sec: int,
    json_body: CapacitiesJsonMap | None,
) -> CapacitiesJsonMap:
    req = client.build_request(
        method,
        target_url,
        headers=headers,
        json=json_body,
        timeout=float(timeout_sec),
    )
    async with asyncio.timeout(float(timeout_sec)):
        resp = await client.send(req)
    resp.raise_for_status()
    if not resp.content:
        return {}
    return _JSON_MAP_ADAPTER.validate_json(resp.content)


@jezz_callable
async def dispatch_capacities_json(
    ctx: CapacitiesWireCtx,
    method: Literal["GET", "POST", "PATCH"],
    endpoint_path: ShortText,
    *,
    query_params: BoundedQueryParams | None = None,
    json_body: CapacitiesJsonMap | None = None,
    idempotency_key: ShortText | None = None,
) -> CapacitiesJsonMap:
    """Dispatch a timeout-bounded non-DELETE JSON request to Capacities REST API 2.0."""
    target_url = _build_endpoint_url(
        ctx.endpoint.base_url,
        endpoint_path,
        query_params,
        allow_insecure_client=(ctx.http_client is not None),
    )
    headers = _build_bearer_headers(
        ctx.endpoint,
        ctx.secret_provider,
        idempotency_key=idempotency_key,
    )
    clamped_timeout = clamp_http_timeout_sec(ctx.endpoint.timeout_sec)
    if ctx.http_client is not None:
        return await _send_request_with_client(
            ctx.http_client,
            method,
            target_url,
            headers,
            clamped_timeout,
            json_body,
        )
    async with httpx.AsyncClient(timeout=float(clamped_timeout)) as owned_client:
        return await _send_request_with_client(
            owned_client,
            method,
            target_url,
            headers,
            clamped_timeout,
            json_body,
        )


def _extract_non_empty_str(
    mapping: Mapping[str, CapacitiesJsonValue],
    key: str,
) -> str | None:
    val = mapping.get(key)
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    return stripped if stripped else None


@jezz_callable
def extract_non_empty_str(
    mapping: CapacitiesJsonMap,
    key: IdentifierStr,
) -> BoundedText | None:
    """Extract a stripped non-empty string value from a JSON mapping or return None."""
    return _extract_non_empty_str(mapping, key)


@jezz_callable
def extract_dict_items(raw_list: CapacitiesJsonValue) -> list[CapacitiesJsonMap]:
    """Filter a JSON value into a list of dictionary items."""
    if not isinstance(raw_list, list):
        return []
    return [item for item in raw_list if isinstance(item, dict)]


@jezz_callable
def verify_space_response(
    space_map: CapacitiesJsonMap,
    expected_space_id: IdentifierStr,
) -> None:
    """Verify GET /space returned id matches configured space_id when present (INV-024)."""
    returned_id = _extract_non_empty_str(space_map, "id")
    if returned_id is not None and returned_id != expected_space_id:
        msg = (
            f"Capacities token space_id mismatch: GET /space returned '{returned_id}', "
            f"expected configured space_id '{expected_space_id}' (INV-024)."
        )
        raise ValueError(msg)


@jezz_callable
def extract_object_revision(obj_map: CapacitiesJsonMap) -> ShortText | None:
    """Extract optimistic concurrency revision token from GET /object response (INV-025)."""
    direct = _extract_non_empty_str(obj_map, "revision")
    if direct is not None:
        return direct
    props = obj_map.get("properties")
    if isinstance(props, dict):
        lu_prop = props.get("lastUpdatedAt")
        if isinstance(lu_prop, dict):
            inner = lu_prop.get("lastUpdatedAt")
            if isinstance(inner, dict):
                prop_rev = _extract_non_empty_str(inner, "value")
                if prop_rev is not None:
                    return prop_rev
    return _extract_non_empty_str(obj_map, "lastUpdated") or _extract_non_empty_str(
        obj_map,
        "updatedAt",
    )


@jezz_callable
def derive_publish_correlation_key(
    space_id: IdentifierStr,
    dossier_id: IdentifierStr,
    target_mode: CapacitiesDraftMode,
) -> IdentifierStr:
    """Compute deterministic CAS watermark and Idempotency-Key for draft publication."""
    raw = f"{space_id}:{dossier_id}:{target_mode.value}".encode()
    digest_prefix = compute_sha256_hex(raw)[:20]
    safe_dossier = _SLUG_CLEAN_RE.sub("_", dossier_id).strip("_")[:48] or "dossier"
    return f"cap_draft_{safe_dossier}_{target_mode.value}_{digest_prefix}"


def _resolve_daily_note_date(target_date: str | None) -> str:
    if target_date is None:
        return datetime.now(UTC).date().isoformat()
    cleaned = target_date.strip()
    if _ISO_DATE_RE.fullmatch(cleaned) is None:
        msg = f"Invalid Capacities daily note date '{target_date}'; expected YYYY-MM-DD."
        raise ValueError(msg)
    return cleaned


def _render_dossier_draft_markdown(
    dossier: EpistemicDossier,
    admitted_claims: Sequence[SynthesizedClaim],
) -> str:
    verdict_by_claim = {v.claim_id: v for v in dossier.verdicts}
    lines = [
        f"# [Augur Draft] {dossier.query}",
        "",
        "Tags: #augur-draft #automated-research",
        f"- Dossier ID: `{dossier.dossier_id}`",
        f"- Synthesizer: `{dossier.synthesizer_model}`",
        f"- Falsifier: `{dossier.falsifier_model}`",
        "",
        "## Synthesized Claims",
    ]
    for claim in admitted_claims:
        verdict = verdict_by_claim[claim.claim_id]
        span_refs = ", ".join(
            f"{s.artifact_uri}[{s.start_byte}:{s.end_byte}]" for s in claim.provenance_spans
        )
        lines.append(
            f"- **{claim.claim_id}** ({verdict.outcome.value}, conf={claim.confidence:.2f}): "
            f"{claim.statement} — Sources: `{span_refs}`"
        )
    return "\n".join(lines)[:60_000]


def _render_frontmatter_draft_markdown(
    dossier: EpistemicDossier,
    admitted_claims: Sequence[SynthesizedClaim],
) -> str:
    title_scalar = json.dumps(f"[Augur Draft] {dossier.query[:96]}")
    dossier_scalar = json.dumps(dossier.dossier_id)
    body = _render_dossier_draft_markdown(dossier, admitted_claims)
    frontmatter = "\n".join(
        (
            "---",
            f"title: {title_scalar}",
            f"description: {dossier_scalar}",
            "tags:",
            "  - augur-draft",
            "  - automated-research",
            "---",
            "",
        )
    )
    return (frontmatter + body)[:60_000]


@jezz_callable
def ensure_patch_frontmatter_markdown(raw_markdown: BoundedText) -> BoundedText:
    """Guarantee PATCH /object/markdown payload begins with a YAML frontmatter block."""
    stripped = raw_markdown.lstrip()
    if stripped.startswith("---\n") or stripped.startswith("---\r\n"):
        return stripped[:60_000]
    first_line = next((line.strip() for line in stripped.splitlines() if line.strip()), "Update")
    desc_scalar = json.dumps(first_line[:240])
    return f"---\ndescription: {desc_scalar}\n---\n{stripped}"[:60_000]


@jezz_callable
def build_draft_endpoint_and_payload(
    dossier: EpistemicDossier,
    target_mode: CapacitiesDraftMode,
    *,
    structure_id: IdentifierStr | None = None,
    target_date: ShortText | None = None,
) -> tuple[ShortText, CapacitiesJsonMap]:
    """Construct live OpenAPI v2 endpoint and SUPPORTED-only body prior to CAS claim."""
    admitted_claims = select_projectable_claims(dossier)
    if target_mode == CapacitiesDraftMode.DAILY_NOTE_APPEND:
        date_iso = _resolve_daily_note_date(target_date)
        return (
            "/blocks/daily-note/append",
            {
                "date": date_iso,
                "markdown": _render_dossier_draft_markdown(dossier, admitted_claims),
            },
        )
    resolved_structure = structure_id.strip() if structure_id is not None else ""
    if not resolved_structure:
        msg = (
            "CapacitiesDraftMode.MARKDOWN_OBJECT requires a non-empty structure_id "
            "(pass structure_id or set CapacitiesConnectorConfig.default_structure_id) (INV-025)."
        )
        raise ValueError(msg)
    return (
        "/object/markdown",
        {
            "structureId": resolved_structure,
            "markdown": _render_frontmatter_draft_markdown(dossier, admitted_claims),
        },
    )


@jezz_callable
def read_ingest_range_from(
    state_store: GuardedStateStore,
    space_id: IdentifierStr,
    default_range_from: UtcIsoTimestampStr,
) -> UtcIsoTimestampStr:
    """Seed GET /objects/time range[from] from OperationalStatePort watermark or config default."""
    rec = state_store.get_state(INGEST_WATERMARK_NAMESPACE, space_id)
    if rec is None:
        return default_range_from
    try:
        parsed = _JSON_MAP_ADAPTER.validate_json(rec.payload_bytes)
    except ValueError:
        return default_range_from
    return (
        _extract_non_empty_str(parsed, "last_updated_from")
        or _extract_non_empty_str(parsed, "range_from")
        or default_range_from
    )


@jezz_callable
def normalize_raw_object_to_envelope(
    raw_obj: CapacitiesJsonMap,
    fallback_space_id: IdentifierStr,
    default_ts: UtcIsoTimestampStr,
) -> ValidatedCoreEnvelope | None:
    """Normalize a Capacities OpenAPI v2 object record into an Alloy ValidatedCoreEnvelope."""
    obj_id = _extract_non_empty_str(raw_obj, "id")
    title = _extract_non_empty_str(raw_obj, "title")
    if obj_id is None or title is None or not is_valid_object_id_segment(obj_id):
        return None
    space_id = _extract_non_empty_str(raw_obj, "spaceId") or fallback_space_id
    structure_type = (
        _extract_non_empty_str(raw_obj, "structureId")
        or _extract_non_empty_str(raw_obj, "type")
        or "object"
    )
    excerpt = (
        _extract_non_empty_str(raw_obj, "markdown")
        or _extract_non_empty_str(raw_obj, "snippet")
        or ""
    )[:32_000]
    raw_ts = (
        _extract_non_empty_str(raw_obj, "lastUpdated")
        or _extract_non_empty_str(raw_obj, "updatedAt")
        or default_ts
    )
    wire_payload = encode_jcs_arbitrary(
        {
            "space_id": space_id,
            "object_id": obj_id,
            "structure_type": structure_type,
            "title": title,
            "markdown_excerpt": excerpt,
            "source_event_at": raw_ts,
        }
    )
    frame = frame_raw_wire(
        event_source=CapacitiesObjectRecord.__event_source__,
        event_discriminator=CapacitiesObjectRecord.__event_discriminator__,
        raw_payload=wire_payload,
        ingested_at=default_ts,
    )
    disposition = ingest_wire_with_model(
        frame,
        CapacitiesObjectRecord,
        default_ts,
        contract=_CAPACITIES_CONTRACT,
    )
    return disposition if isinstance(disposition, ValidatedCoreEnvelope) else None
