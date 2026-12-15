"""Capacities REST API 2.0 Dual-Plane Connector (Plane A Alloy ingest + Plane B Monty/MCP tools)."""

import asyncio
import contextlib
import re
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Annotated, ClassVar, Final, Literal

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
    CasConflictError,
    CredentialVaultUriRef,
    OperationalStatePort,
    compute_sha256_hex,
)
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    BoundedText,
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    NonNegativeInt,
    PositiveInt,
    ShortText,
    jezz_callable,
)
from jezz.secrets import (
    GuardedSecretProvider,
    SecretProviderPort,
    build_default_secret_registry,
)
from pydantic import BaseModel, Field, TypeAdapter

from augur.domain import (
    BoundConnectorCapability,
    BoundedHttpTimeoutSec,
    BoundedIngestBatchLimit,
    ConnectorCapabilitySpec,
    EpistemicDossier,
    HttpUrlStr,
    MutationPosture,
    clamp_http_timeout_sec,
)

type _JsonScalar = str | int | float | bool | None
type CapacitiesJsonValue = _JsonScalar | list[CapacitiesJsonValue] | dict[str, CapacitiesJsonValue]
type CapacitiesJsonMap = dict[str, CapacitiesJsonValue]
type GuardedStateStore = Annotated[OperationalStatePort, InstanceGuard(OperationalStatePort)]
type GuardedAsyncHttpClient = Annotated[httpx.AsyncClient, InstanceGuard(httpx.AsyncClient)]
type BoundedSearchLimit = Annotated[int, Field(ge=1, le=100)]
type ObjectIdBatch = Annotated[Sequence[IdentifierStr], Field(min_length=1, max_length=25)]
type DossierWireJson = Annotated[str, Field(min_length=2, max_length=262_144)]

_JSON_MAP_ADAPTER: Final[TypeAdapter[CapacitiesJsonMap]] = TypeAdapter(CapacitiesJsonMap)
_PUBLISH_STATE_NAMESPACE: Final[str] = "capacities_v2_draft_watermarks"
_SECRET_AUDIT_REASON: Final[str] = "augur Capacities REST API 2.0 host bearer resolution"
_DEFAULT_INGEST_TIMESTAMP: Final[str] = "2026-12-15T00:00:00.000Z"
_SLUG_CLEAN_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_-]+")
_CAS_CLAIM_MAX_ATTEMPTS: Final[int] = 4


class CapacitiesDraftMode(StrEnum):
    """Non-destructive Capacities v2 draft publication target mode (INV-007)."""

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


class CapacitiesConnectorConfig(BaseModel):
    """Configuration for Capacities REST API 2.0 connector enforcing vault URI auth (INV-006)."""

    model_config = STRICT_FROZEN_CONFIG

    connector_id: IdentifierStr = "capacities"
    space_id: IdentifierStr
    credential_ref: CredentialVaultUriRef
    base_url: HttpUrlStr = "https://api.capacities.io"
    timeout_sec: BoundedHttpTimeoutSec = 15
    default_search_term: ShortText = "*"
    default_ingest_timestamp: UtcIsoTimestampStr = _DEFAULT_INGEST_TIMESTAMP

    @classmethod
    @jezz_callable
    def from_unclamped(
        cls,
        *,
        space_id: IdentifierStr,
        credential_ref: CredentialVaultUriRef,
        base_url: HttpUrlStr = "https://api.capacities.io",
        timeout_sec: NonNegativeInt = 15,
        connector_id: IdentifierStr = "capacities",
        default_search_term: ShortText = "*",
    ) -> CapacitiesConnectorConfig:
        """Clamp raw HTTP timeout requests into [1, 30] seconds (INV-006)."""
        return cls(
            connector_id=connector_id,
            space_id=space_id,
            credential_ref=credential_ref,
            base_url=base_url,
            timeout_sec=clamp_http_timeout_sec(timeout_sec),
            default_search_term=default_search_term,
        )


class _PersistedDraftWatermark(BaseModel):
    """Internal optimistic-CAS state record tracking draft publication idempotency."""

    model_config = STRICT_FROZEN_CONFIG

    status: Literal["in_flight", "published", "failed"]
    remote_object_id: IdentifierStr
    endpoint_used: ShortText


class CapacitiesDraftPublishReceipt(BaseModel):
    """Idempotent publication receipt backed by ``bedrock`` ``OperationalStatePort`` (INV-007)."""

    model_config = STRICT_FROZEN_CONFIG

    correlation_key: IdentifierStr
    space_id: IdentifierStr
    remote_object_id: IdentifierStr
    endpoint_used: ShortText
    draft_tag: IdentifierStr = "augur-draft"
    deduplicated: bool
    cas_version: PositiveInt


def _is_valid_object_id_segment(raw_id: str) -> bool:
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


def _validate_and_quote_object_id(raw_id: str) -> str:
    if not _is_valid_object_id_segment(raw_id):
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
    config: CapacitiesConnectorConfig,
    secret_provider: SecretProviderPort,
) -> dict[str, str]:
    resolved_cred = secret_provider.resolve_uri(
        config.credential_ref.uri,
        reason=_SECRET_AUDIT_REASON,
    )
    return {
        "Authorization": f"Bearer {resolved_cred.get_secret_value()}",
        "Accept": "application/json",
    }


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


async def _dispatch_capacities_json(
    config: CapacitiesConnectorConfig,
    secret_provider: SecretProviderPort,
    http_client: httpx.AsyncClient | None,
    method: Literal["GET", "POST", "PATCH"],
    target_url: httpx.URL,
    *,
    json_body: CapacitiesJsonMap | None = None,
) -> CapacitiesJsonMap:
    headers = _build_bearer_headers(config, secret_provider)
    clamped_timeout = clamp_http_timeout_sec(config.timeout_sec)
    if http_client is not None:
        return await _send_request_with_client(
            http_client,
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


def _derive_publish_correlation_key(
    space_id: str,
    dossier_id: str,
    target_mode: CapacitiesDraftMode,
) -> IdentifierStr:
    raw = f"{space_id}:{dossier_id}:{target_mode.value}".encode()
    digest_prefix = compute_sha256_hex(raw)[:20]
    safe_dossier = _SLUG_CLEAN_RE.sub("_", dossier_id).strip("_")[:48] or "dossier"
    return f"cap_draft_{safe_dossier}_{target_mode.value}_{digest_prefix}"


def _render_dossier_draft_markdown(dossier: EpistemicDossier) -> str:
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
    for claim in dossier.claims:
        verdict = verdict_by_claim[claim.claim_id]
        span_refs = ", ".join(
            f"{s.artifact_uri}[{s.start_byte}:{s.end_byte}]" for s in claim.provenance_spans
        )
        lines.append(
            f"- **{claim.claim_id}** ({verdict.outcome.value}, conf={claim.confidence:.2f}): "
            f"{claim.statement} — Sources: `{span_refs}`"
        )
    return "\n".join(lines)[:60_000]


def _endpoint_and_payload_for_draft(
    space_id: str,
    dossier: EpistemicDossier,
    target_mode: CapacitiesDraftMode,
) -> tuple[str, CapacitiesJsonMap]:
    md_text = _render_dossier_draft_markdown(dossier)
    if target_mode == CapacitiesDraftMode.DAILY_NOTE_APPEND:
        return (
            "/blocks/daily-note/append",
            {
                "spaceId": space_id,
                "mdText": md_text,
                "noTimeStamp": False,
            },
        )
    return (
        "/object/markdown",
        {
            "spaceId": space_id,
            "title": f"[Augur Draft] {dossier.query[:96]}",
            "mdText": md_text,
            "tags": ["augur-draft"],
        },
    )


def _receipt_from_watermark(
    correlation_key: str,
    space_id: str,
    wm: _PersistedDraftWatermark,
    cas_version: int,
    *,
    deduplicated: bool,
) -> CapacitiesDraftPublishReceipt:
    return CapacitiesDraftPublishReceipt(
        correlation_key=correlation_key,
        space_id=space_id,
        remote_object_id=wm.remote_object_id,
        endpoint_used=wm.endpoint_used,
        deduplicated=deduplicated,
        cas_version=max(1, cas_version),
    )


def _inspect_persisted_watermark(
    raw_payload: bytes,
    correlation_key: str,
    space_id: str,
    version: int,
) -> CapacitiesDraftPublishReceipt | None:
    wm = _PersistedDraftWatermark.model_validate_json(raw_payload.decode("utf-8"))
    if wm.status == "published":
        return _receipt_from_watermark(
            correlation_key,
            space_id,
            wm,
            version,
            deduplicated=True,
        )
    if wm.status == "in_flight":
        msg = (
            f"Concurrent publication for '{correlation_key}' is already in_flight "
            f"(version={version}) (INV-012)."
        )
        raise CasConflictError(msg)
    return None


def _try_single_cas_claim(
    state_store: OperationalStatePort,
    correlation_key: str,
    space_id: str,
    in_flight_bytes: bytes,
    now_ms: int,
) -> tuple[int | None, CapacitiesDraftPublishReceipt | None]:
    existing = state_store.get_state(_PUBLISH_STATE_NAMESPACE, correlation_key)
    expected_version = 0
    if existing is not None:
        dedup = _inspect_persisted_watermark(
            existing.payload_bytes,
            correlation_key,
            space_id,
            existing.version,
        )
        if dedup is not None:
            return None, dedup
        expected_version = existing.version
    claimed = state_store.put_state_cas(
        _PUBLISH_STATE_NAMESPACE,
        correlation_key,
        in_flight_bytes,
        expected_version=expected_version,
        updated_at_epoch_ms=now_ms,
    )
    return claimed.version, None


def _resolve_cas_conflict_dedup(
    state_store: OperationalStatePort,
    correlation_key: str,
    space_id: str,
) -> CapacitiesDraftPublishReceipt | None:
    winner = state_store.get_state(_PUBLISH_STATE_NAMESPACE, correlation_key)
    if winner is None:
        return None
    return _inspect_persisted_watermark(
        winner.payload_bytes,
        correlation_key,
        space_id,
        winner.version,
    )


def _claim_or_deduplicate_watermark(
    state_store: OperationalStatePort,
    correlation_key: str,
    space_id: str,
    endpoint: str,
    now_ms: int,
) -> tuple[int | None, CapacitiesDraftPublishReceipt | None]:
    in_flight_bytes = (
        _PersistedDraftWatermark(
            status="in_flight",
            remote_object_id="pending",
            endpoint_used=endpoint,
        )
        .model_dump_json()
        .encode("utf-8")
    )
    budget = LoopBudget(max_steps=_CAS_CLAIM_MAX_ATTEMPTS)
    attempt = 0
    while attempt < _CAS_CLAIM_MAX_ATTEMPTS:
        budget.tick()
        attempt += 1
        try:
            return _try_single_cas_claim(
                state_store,
                correlation_key,
                space_id,
                in_flight_bytes,
                now_ms,
            )
        except CasConflictError:
            dedup = _resolve_cas_conflict_dedup(state_store, correlation_key, space_id)
            if dedup is not None:
                return None, dedup
            if attempt >= _CAS_CLAIM_MAX_ATTEMPTS:
                raise
    msg = f"Exhausted CAS retry budget claiming watermark '{correlation_key}'."
    raise CasConflictError(msg)


def _mark_watermark_failed(
    state_store: OperationalStatePort,
    correlation_key: str,
    endpoint: str,
    claimed_ver: int,
    now_ms: int,
) -> None:
    failed_bytes = (
        _PersistedDraftWatermark(
            status="failed",
            remote_object_id="failed",
            endpoint_used=endpoint,
        )
        .model_dump_json()
        .encode("utf-8")
    )
    with contextlib.suppress(CasConflictError):
        state_store.put_state_cas(
            _PUBLISH_STATE_NAMESPACE,
            correlation_key,
            failed_bytes,
            expected_version=claimed_ver,
            updated_at_epoch_ms=now_ms,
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
async def publish_dossier_to_capacities(
    dossier: EpistemicDossier,
    config: CapacitiesConnectorConfig,
    *,
    state_store: GuardedStateStore,
    secret_provider: GuardedSecretProvider | None = None,
    target_mode: CapacitiesDraftMode = CapacitiesDraftMode.MARKDOWN_OBJECT,
    http_client: GuardedAsyncHttpClient | None = None,
) -> CapacitiesDraftPublishReceipt:
    """Publish ``dossier`` as an automated Capacities draft with optimistic-CAS deduplication."""
    active_secrets: SecretProviderPort = (
        secret_provider if secret_provider is not None else build_default_secret_registry()
    )
    correlation_key = _derive_publish_correlation_key(
        config.space_id,
        dossier.dossier_id,
        target_mode,
    )
    endpoint, payload = _endpoint_and_payload_for_draft(config.space_id, dossier, target_mode)
    now_ms = max(0, int(time.time() * 1000))

    claimed_ver, existing_receipt = _claim_or_deduplicate_watermark(
        state_store,
        correlation_key,
        config.space_id,
        endpoint,
        now_ms,
    )
    if existing_receipt is not None or claimed_ver is None:
        assert existing_receipt is not None
        return existing_receipt

    try:
        target_url = _build_endpoint_url(
            config.base_url,
            endpoint,
            allow_insecure_client=(http_client is not None),
        )
        resp_map = await _dispatch_capacities_json(
            config,
            active_secrets,
            http_client,
            "POST",
            target_url,
            json_body=payload,
        )
        raw_id = _extract_non_empty_str(resp_map, "id")
        remote_id = raw_id if raw_id is not None else f"draft-{dossier.dossier_id}"
        published_wm = _PersistedDraftWatermark(
            status="published",
            remote_object_id=remote_id,
            endpoint_used=endpoint,
        )
    except BaseException:
        _mark_watermark_failed(state_store, correlation_key, endpoint, claimed_ver, now_ms)
        raise

    sealed = state_store.put_state_cas(
        _PUBLISH_STATE_NAMESPACE,
        correlation_key,
        published_wm.model_dump_json().encode("utf-8"),
        expected_version=claimed_ver,
        updated_at_epoch_ms=now_ms,
    )
    return _receipt_from_watermark(
        correlation_key,
        config.space_id,
        published_wm,
        sealed.version,
        deduplicated=False,
    )


def _extract_dict_items(raw_list: CapacitiesJsonValue) -> list[CapacitiesJsonMap]:
    if not isinstance(raw_list, list):
        return []
    return [item for item in raw_list if isinstance(item, dict)]


def _normalize_raw_object_to_envelope(
    raw_obj: CapacitiesJsonMap,
    fallback_space_id: str,
    default_ts: str,
) -> ValidatedCoreEnvelope | None:
    obj_id = _extract_non_empty_str(raw_obj, "id")
    title = _extract_non_empty_str(raw_obj, "title")
    if obj_id is None or title is None or not _is_valid_object_id_segment(obj_id):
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


def _build_capacities_specs(connector_id: str) -> tuple[ConnectorCapabilitySpec, ...]:
    return (
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="capacities_list_spaces",
            description="List accessible Capacities spaces via GET /spaces.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="capacities_search_objects",
            description="Search Capacities objects in the configured space via POST /search.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="capacities_read_objects",
            description="Fetch Capacities object details by ID batch via GET /objects.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="capacities_publish_draft",
            description="Publish an automated EpistemicDossier draft with CAS deduplication.",
            posture=MutationPosture.DRAFT_ONLY,
            posture_rank=1,
        ),
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="capacities_patch_object",
            description="Patch an existing Capacities object (requires GATED_WRITE approval).",
            posture=MutationPosture.GATED_WRITE,
            posture_rank=2,
            idempotent=False,
        ),
    )


class CapacitiesConnector:
    """Dual-Plane Capacities REST API 2.0 connector structurally omitting DELETE endpoints."""

    @jezz_callable
    def __init__(
        self,
        config: CapacitiesConnectorConfig,
        *,
        state_store: GuardedStateStore,
        secret_provider: GuardedSecretProvider | None = None,
        http_client: GuardedAsyncHttpClient | None = None,
    ) -> None:
        self._config: CapacitiesConnectorConfig = config
        self._state_store: OperationalStatePort = state_store
        self._secret_provider: SecretProviderPort = (
            secret_provider if secret_provider is not None else build_default_secret_registry()
        )
        self._http_client: httpx.AsyncClient | None = http_client

    @property
    def connector_id(self) -> IdentifierStr:
        """Stable connector namespace identifier."""
        return self._config.connector_id

    @jezz_callable
    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        """Return Plane B capability descriptors across READ_ONLY, DRAFT_ONLY, and GATED_WRITE."""
        return _build_capacities_specs(self._config.connector_id)

    @jezz_callable
    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        """Bind Plane B callables encapsulating host-only vault resolution (INV-004, INV-006)."""
        cfg = self._config
        secrets = self._secret_provider
        store = self._state_store
        client = self._http_client
        allow_insecure = client is not None
        specs = {s.name: s for s in self.capability_specs()}

        async def capacities_list_spaces() -> CapacitiesJsonMap:
            return await _dispatch_capacities_json(
                cfg,
                secrets,
                client,
                "GET",
                _build_endpoint_url(cfg.base_url, "/spaces", allow_insecure_client=allow_insecure),
            )

        async def capacities_search_objects(
            query: ShortText,
            limit: BoundedSearchLimit = 10,
        ) -> CapacitiesJsonMap:
            body: CapacitiesJsonMap = {
                "spaceId": cfg.space_id,
                "searchTerm": query,
                "limit": limit,
            }
            return await _dispatch_capacities_json(
                cfg,
                secrets,
                client,
                "POST",
                _build_endpoint_url(cfg.base_url, "/search", allow_insecure_client=allow_insecure),
                json_body=body,
            )

        async def capacities_read_objects(object_ids: ObjectIdBatch) -> CapacitiesJsonMap:
            encoded_ids = [_validate_and_quote_object_id(oid) for oid in object_ids]
            params = {"spaceId": cfg.space_id, "ids": ",".join(encoded_ids)}
            return await _dispatch_capacities_json(
                cfg,
                secrets,
                client,
                "GET",
                _build_endpoint_url(
                    cfg.base_url,
                    "/objects",
                    params,
                    allow_insecure_client=allow_insecure,
                ),
            )

        async def capacities_publish_draft(
            dossier_json: DossierWireJson,
            target_mode: CapacitiesDraftMode = CapacitiesDraftMode.MARKDOWN_OBJECT,
        ) -> CapacitiesDraftPublishReceipt:
            parsed_dossier = EpistemicDossier.model_validate_json(dossier_json)
            return await publish_dossier_to_capacities(
                parsed_dossier,
                cfg,
                state_store=store,
                secret_provider=secrets,
                target_mode=target_mode,
                http_client=client,
            )

        async def capacities_patch_object(
            object_id: IdentifierStr,
            markdown_body: BoundedText,
        ) -> CapacitiesJsonMap:
            encoded_id = _validate_and_quote_object_id(object_id)
            patch_body: CapacitiesJsonMap = {
                "spaceId": cfg.space_id,
                "mdText": markdown_body,
            }
            return await _dispatch_capacities_json(
                cfg,
                secrets,
                client,
                "PATCH",
                _build_endpoint_url(
                    cfg.base_url,
                    f"/objects/{encoded_id}",
                    allow_insecure_client=allow_insecure,
                ),
                json_body=patch_body,
            )

        return (
            BoundConnectorCapability(
                spec=specs["capacities_list_spaces"],
                handler=capacities_list_spaces,
            ),
            BoundConnectorCapability(
                spec=specs["capacities_search_objects"],
                handler=capacities_search_objects,
            ),
            BoundConnectorCapability(
                spec=specs["capacities_read_objects"],
                handler=capacities_read_objects,
            ),
            BoundConnectorCapability(
                spec=specs["capacities_publish_draft"],
                handler=capacities_publish_draft,
            ),
            BoundConnectorCapability(
                spec=specs["capacities_patch_object"],
                handler=capacities_patch_object,
            ),
        )

    @jezz_callable
    async def ingest_batch(
        self,
        *,
        limit: BoundedIngestBatchLimit = 50,
    ) -> tuple[ValidatedCoreEnvelope, ...]:
        """Execute Plane A ingestion (GET /spaces, POST /search, GET /objects) into Alloy Core."""
        cfg = self._config
        allow_insecure = self._http_client is not None
        _ = await _dispatch_capacities_json(
            cfg,
            self._secret_provider,
            self._http_client,
            "GET",
            _build_endpoint_url(cfg.base_url, "/spaces", allow_insecure_client=allow_insecure),
        )
        search_map = await _dispatch_capacities_json(
            cfg,
            self._secret_provider,
            self._http_client,
            "POST",
            _build_endpoint_url(cfg.base_url, "/search", allow_insecure_client=allow_insecure),
            json_body={
                "spaceId": cfg.space_id,
                "searchTerm": cfg.default_search_term,
                "limit": limit,
            },
        )
        hits = _extract_dict_items(search_map.get("results"))
        candidate_ids = [
            cid
            for h in hits
            if (cid := _extract_non_empty_str(h, "id")) is not None
            and _is_valid_object_id_segment(cid)
        ][:limit]
        if not candidate_ids:
            return ()

        encoded_ids = [_validate_and_quote_object_id(cid) for cid in candidate_ids[:25]]
        params = {"spaceId": cfg.space_id, "ids": ",".join(encoded_ids)}
        objects_map = await _dispatch_capacities_json(
            cfg,
            self._secret_provider,
            self._http_client,
            "GET",
            _build_endpoint_url(
                cfg.base_url,
                "/objects",
                params,
                allow_insecure_client=allow_insecure,
            ),
        )
        raw_objects = _extract_dict_items(objects_map.get("objects")) or hits
        envelopes: list[ValidatedCoreEnvelope] = []
        for raw_obj in raw_objects[:limit]:
            env = _normalize_raw_object_to_envelope(
                raw_obj,
                cfg.space_id,
                cfg.default_ingest_timestamp,
            )
            if env is not None:
                envelopes.append(env)
        return tuple(envelopes)
