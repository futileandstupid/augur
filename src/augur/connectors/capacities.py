"""Capacities REST API 2.0 Dual-Plane Connector (Plane A Alloy ingest + Plane B Monty/MCP tools)."""

import contextlib
import time
from typing import Final, Literal, TypedDict, Unpack

import httpx
from alloy.domain import UtcIsoTimestampStr, ValidatedCoreEnvelope
from bedrock.domain import CasConflictError, CredentialVaultUriRef, OperationalStatePort
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    BoundedText,
    IdentifierStr,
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
from pydantic import BaseModel

from augur.connectors._capacities_wire import (
    DEFAULT_CAPACITIES_API_VERSION,
    DEFAULT_INGEST_RANGE_FROM,
    DEFAULT_INGEST_TIMESTAMP,
    INGEST_WATERMARK_NAMESPACE,
    PUBLISH_STATE_NAMESPACE,
    BoundedSearchLimit,
    CapacitiesConfigExtras,
    CapacitiesDraftMode,
    CapacitiesEndpointSpec,
    CapacitiesJsonMap,
    CapacitiesJsonValue,
    CapacitiesObjectRecord,
    CapacitiesWireCtx,
    DossierWireJson,
    DossierWirePayload,
    GuardedAsyncHttpClient,
    GuardedStateStore,
    ObjectIdBatch,
    build_draft_endpoint_and_payload,
    derive_publish_correlation_key,
    dispatch_capacities_json,
    ensure_patch_frontmatter_markdown,
    extract_dict_items,
    extract_non_empty_str,
    extract_object_revision,
    is_valid_object_id_segment,
    normalize_raw_object_to_envelope,
    parse_dossier_wire_payload,
    read_ingest_range_from,
    validate_and_quote_object_id,
    verify_space_response,
)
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

_CAS_CLAIM_MAX_ATTEMPTS: Final[int] = 4


class CapacitiesConnectorConfig(BaseModel):
    """Configuration for Capacities REST API 2.0 connector enforcing vault URI auth (INV-006)."""

    model_config = STRICT_FROZEN_CONFIG

    connector_id: IdentifierStr = "capacities"
    space_id: IdentifierStr
    credential_ref: CredentialVaultUriRef
    base_url: HttpUrlStr = "https://api.capacities.io"
    timeout_sec: BoundedHttpTimeoutSec = 15
    api_version: ShortText = DEFAULT_CAPACITIES_API_VERSION
    default_structure_id: IdentifierStr | None = None
    default_range_from: UtcIsoTimestampStr = DEFAULT_INGEST_RANGE_FROM
    default_search_term: ShortText = "*"
    default_ingest_timestamp: UtcIsoTimestampStr = DEFAULT_INGEST_TIMESTAMP

    @classmethod
    @jezz_callable
    def from_unclamped(
        cls,
        *,
        space_id: IdentifierStr,
        credential_ref: CredentialVaultUriRef,
        base_url: HttpUrlStr = "https://api.capacities.io",
        timeout_sec: NonNegativeInt = 15,
        **extras: Unpack[CapacitiesConfigExtras],
    ) -> CapacitiesConnectorConfig:
        """Clamp raw HTTP timeout requests into [1, 30] seconds (INV-006, INV-024)."""
        return cls(
            connector_id=extras.get("connector_id", "capacities"),
            space_id=space_id,
            credential_ref=credential_ref,
            base_url=base_url,
            timeout_sec=clamp_http_timeout_sec(timeout_sec),
            api_version=extras.get("api_version", DEFAULT_CAPACITIES_API_VERSION),
            default_structure_id=extras.get("default_structure_id"),
            default_range_from=extras.get("default_range_from", DEFAULT_INGEST_RANGE_FROM),
            default_search_term=extras.get("default_search_term", "*"),
        )


class CapacitiesPublishOptions(TypedDict, total=False):
    """Optional publication arguments accepted by ``publish_dossier_to_capacities``."""

    secret_provider: GuardedSecretProvider | None
    target_mode: CapacitiesDraftMode
    structure_id: IdentifierStr | None
    target_date: ShortText | None
    http_client: GuardedAsyncHttpClient | None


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


def _build_wire_ctx(
    config: CapacitiesConnectorConfig,
    secret_provider: SecretProviderPort,
    http_client: httpx.AsyncClient | None,
) -> CapacitiesWireCtx:
    return CapacitiesWireCtx(
        endpoint=CapacitiesEndpointSpec(
            base_url=config.base_url,
            timeout_sec=config.timeout_sec,
            api_version=config.api_version,
            credential_ref=config.credential_ref,
        ),
        secret_provider=secret_provider,
        http_client=http_client,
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
    existing = state_store.get_state(PUBLISH_STATE_NAMESPACE, correlation_key)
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
        PUBLISH_STATE_NAMESPACE,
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
    winner = state_store.get_state(PUBLISH_STATE_NAMESPACE, correlation_key)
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
            PUBLISH_STATE_NAMESPACE,
            correlation_key,
            failed_bytes,
            expected_version=claimed_ver,
            updated_at_epoch_ms=now_ms,
        )


@jezz_callable
async def publish_dossier_to_capacities(
    dossier: EpistemicDossier,
    config: CapacitiesConnectorConfig,
    *,
    state_store: GuardedStateStore,
    **options: Unpack[CapacitiesPublishOptions],
) -> CapacitiesDraftPublishReceipt:
    """Publish ``dossier`` as an automated Capacities draft with optimistic-CAS deduplication."""
    secret_provider = options.get("secret_provider")
    target_mode = options.get("target_mode", CapacitiesDraftMode.DAILY_NOTE_APPEND)
    raw_structure = options.get("structure_id")
    resolved_structure = raw_structure if raw_structure is not None else config.default_structure_id
    target_date = options.get("target_date")
    http_client = options.get("http_client")

    active_secrets: SecretProviderPort = (
        secret_provider if secret_provider is not None else build_default_secret_registry()
    )
    endpoint, payload = build_draft_endpoint_and_payload(
        dossier,
        target_mode,
        structure_id=resolved_structure,
        target_date=target_date,
    )
    correlation_key = derive_publish_correlation_key(
        config.space_id,
        dossier.dossier_id,
        target_mode,
    )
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

    ctx = _build_wire_ctx(config, active_secrets, http_client)
    try:
        resp_map = await dispatch_capacities_json(
            ctx,
            "POST",
            endpoint,
            json_body=payload,
            idempotency_key=correlation_key,
        )
        raw_id = extract_non_empty_str(resp_map, "id")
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
        PUBLISH_STATE_NAMESPACE,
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


def _build_capacities_specs(connector_id: str) -> tuple[ConnectorCapabilitySpec, ...]:
    return (
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="capacities_list_spaces",
            description="Inspect configured Capacities space metadata via GET /space.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="capacities_list_structures",
            description="List visible structures and collections via GET /space/structures.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="capacities_search_objects",
            description="Search Capacities objects in the space via POST /objects/search.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="capacities_read_objects",
            description="Fetch Capacities object Markdown/metadata via GET /object/markdown.",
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
            description="Patch object frontmatter via PATCH /object/markdown with revision guard.",
            posture=MutationPosture.GATED_WRITE,
            posture_rank=2,
            idempotent=False,
        ),
    )


async def _fetch_verified_space(
    ctx: CapacitiesWireCtx,
    expected_space_id: IdentifierStr,
) -> CapacitiesJsonMap:
    space_map = await dispatch_capacities_json(ctx, "GET", "/space")
    verify_space_response(space_map, expected_space_id)
    return space_map


async def _read_objects_bounded(
    ctx: CapacitiesWireCtx,
    object_ids: ObjectIdBatch,
    *,
    include_metadata: bool = False,
) -> CapacitiesJsonMap:
    budget = LoopBudget(max_steps=len(object_ids))
    items: list[CapacitiesJsonValue] = []
    for raw_id in object_ids:
        budget.tick()
        _ = validate_and_quote_object_id(raw_id)
        md_map = await dispatch_capacities_json(
            ctx,
            "GET",
            "/object/markdown",
            query_params={"id": raw_id},
        )
        entry: CapacitiesJsonMap = dict(md_map)
        if include_metadata:
            meta_map = await dispatch_capacities_json(
                ctx,
                "GET",
                "/object",
                query_params={"id": raw_id},
            )
            entry["metadata"] = meta_map
            rev = extract_object_revision(meta_map)
            if rev is not None:
                entry["revision"] = rev
        items.append(entry)
    return {"objects": items}


async def _patch_object_with_revision_guard(
    ctx: CapacitiesWireCtx,
    object_id: IdentifierStr,
    markdown_body: BoundedText,
    expected_revision: IdentifierStr,
) -> CapacitiesJsonMap:
    expected_clean = expected_revision.strip()
    if not expected_clean:
        msg = "capacities_patch_object requires a non-empty expected_revision (INV-025)."
        raise ValueError(msg)
    _ = validate_and_quote_object_id(object_id)
    current_obj = await dispatch_capacities_json(
        ctx,
        "GET",
        "/object",
        query_params={"id": object_id},
    )
    observed_rev = extract_object_revision(current_obj)
    if observed_rev is None or observed_rev != expected_clean:
        msg = (
            f"Optimistic revision check failed for '{object_id}': "
            f"expected revision '{expected_clean}', observed '{observed_rev}' (INV-025)."
        )
        raise CasConflictError(msg)
    patch_body: CapacitiesJsonMap = {
        "id": object_id,
        "markdown": ensure_patch_frontmatter_markdown(markdown_body),
    }
    return await dispatch_capacities_json(
        ctx,
        "PATCH",
        "/object/markdown",
        json_body=patch_body,
    )


async def _hydrate_ingest_candidates(
    ctx: CapacitiesWireCtx,
    config: CapacitiesConnectorConfig,
    hits: list[CapacitiesJsonMap],
    limit: int,
) -> tuple[ValidatedCoreEnvelope, ...]:
    valid_hits = [
        h
        for h in hits
        if (cid := extract_non_empty_str(h, "id")) is not None and is_valid_object_id_segment(cid)
    ][:limit]
    if not valid_hits:
        return ()
    budget = LoopBudget(max_steps=len(valid_hits))
    envelopes: list[ValidatedCoreEnvelope] = []
    for summary in valid_hits:
        budget.tick()
        obj_id = extract_non_empty_str(summary, "id")
        if obj_id is None:
            continue
        md_map = await dispatch_capacities_json(
            ctx,
            "GET",
            "/object/markdown",
            query_params={"id": obj_id},
        )
        merged: CapacitiesJsonMap = dict(summary)
        merged["markdown"] = md_map.get("markdown")
        if merged.get("structureId") is None:
            merged["structureId"] = md_map.get("structureId")
        env = normalize_raw_object_to_envelope(
            merged,
            config.space_id,
            config.default_ingest_timestamp,
        )
        if env is not None:
            envelopes.append(env)
    return tuple(envelopes)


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

    def _wire_ctx(self) -> CapacitiesWireCtx:
        return _build_wire_ctx(self._config, self._secret_provider, self._http_client)

    @jezz_callable
    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        """Bind Plane B callables encapsulating host-only vault resolution (INV-004, INV-024)."""
        ctx = self._wire_ctx()
        cfg = self._config
        store = self._state_store
        specs = {s.name: s for s in self.capability_specs()}

        async def capacities_list_spaces() -> CapacitiesJsonMap:
            return await _fetch_verified_space(ctx, cfg.space_id)

        async def capacities_list_structures() -> CapacitiesJsonMap:
            return await dispatch_capacities_json(ctx, "GET", "/space/structures")

        async def capacities_search_objects(
            query: ShortText,
            limit: BoundedSearchLimit = 10,
            structure_id: IdentifierStr | None = None,
        ) -> CapacitiesJsonMap:
            body: CapacitiesJsonMap = {
                "query": query,
                "limit": min(limit, 50),
            }
            if structure_id is not None and structure_id.strip():
                body["structureIds"] = [structure_id.strip()]
            return await dispatch_capacities_json(ctx, "POST", "/objects/search", json_body=body)

        async def capacities_read_objects(
            object_ids: ObjectIdBatch,
            *,
            include_metadata: bool = False,
        ) -> CapacitiesJsonMap:
            return await _read_objects_bounded(ctx, object_ids, include_metadata=include_metadata)

        async def capacities_publish_draft(
            dossier_json: DossierWirePayload,
            target_mode: CapacitiesDraftMode = CapacitiesDraftMode.DAILY_NOTE_APPEND,
            structure_id: IdentifierStr | None = None,
            target_date: ShortText | None = None,
        ) -> CapacitiesDraftPublishReceipt:
            parsed_dossier = parse_dossier_wire_payload(dossier_json)
            return await publish_dossier_to_capacities(
                parsed_dossier,
                cfg,
                state_store=store,
                secret_provider=ctx.secret_provider,
                target_mode=target_mode,
                structure_id=structure_id,
                target_date=target_date,
                http_client=ctx.http_client,
            )

        async def capacities_patch_object(
            object_id: IdentifierStr,
            markdown_body: BoundedText,
            *,
            expected_revision: IdentifierStr,
        ) -> CapacitiesJsonMap:
            return await _patch_object_with_revision_guard(
                ctx,
                object_id,
                markdown_body,
                expected_revision,
            )

        return (
            BoundConnectorCapability(
                spec=specs["capacities_list_spaces"],
                handler=capacities_list_spaces,
            ),
            BoundConnectorCapability(
                spec=specs["capacities_list_structures"],
                handler=capacities_list_structures,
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
        """Execute Plane A ingestion (GET /space, GET /objects/time, GET /object/markdown)."""
        ctx = self._wire_ctx()
        _ = await _fetch_verified_space(ctx, self._config.space_id)
        range_from = read_ingest_range_from(
            self._state_store,
            self._config.space_id,
            self._config.default_range_from,
        )
        time_params = {
            "mode": "lastUpdated",
            "range[from]": range_from,
            "pageSize": str(min(limit, 100)),
        }
        time_map = await dispatch_capacities_json(
            ctx,
            "GET",
            "/objects/time",
            query_params=time_params,
        )
        hits = extract_dict_items(time_map.get("results"))
        return await _hydrate_ingest_candidates(ctx, self._config, hits, limit)


__all__ = (
    "DEFAULT_CAPACITIES_API_VERSION",
    "DEFAULT_INGEST_RANGE_FROM",
    "INGEST_WATERMARK_NAMESPACE",
    "BoundedSearchLimit",
    "CapacitiesConfigExtras",
    "CapacitiesConnector",
    "CapacitiesConnectorConfig",
    "CapacitiesDraftMode",
    "CapacitiesDraftPublishReceipt",
    "CapacitiesJsonMap",
    "CapacitiesJsonValue",
    "CapacitiesObjectRecord",
    "CapacitiesPublishOptions",
    "DossierWireJson",
    "DossierWirePayload",
    "build_draft_endpoint_and_payload",
    "parse_dossier_wire_payload",
    "publish_dossier_to_capacities",
)
