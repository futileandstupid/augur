"""Verification suite for Capacities REST API 2.0 Dual-Plane Connector (INV-006..013, 024..028)."""

import asyncio
import inspect
import json
from collections.abc import Awaitable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import httpx
import pytest
from bedrock.domain import (
    ArtifactWriteReceipt,
    CasConflictError,
    ProvenanceSpan,
    VersionedStateRecord,
    compute_sha256_hex,
    parse_credential_vault_uri,
)
from bedrock.local import LocalSqliteStateStore
from hypothesis import given, settings
from hypothesis import strategies as st
from jezz.guards import ContainedPath
from jezz.secrets import EnvVarSecretProvider
from pydantic import TypeAdapter, ValidationError

from augur.connectors import (
    CapacitiesConnector,
    CapacitiesConnectorConfig,
    CapacitiesDraftMode,
    CapacitiesDraftPublishReceipt,
    CapacitiesObjectRecord,
    DossierWireJson,
    DossierWirePayload,
    parse_dossier_wire_payload,
    publish_dossier_to_capacities,
)
from augur.domain import (
    ClaimDisposition,
    ConnectorPort,
    EpistemicDossier,
    FalsificationVerdict,
    MutationPosture,
    SynthesizedClaim,
)
from augur.sandbox import build_posture_scoped_toolset

_FIXTURE_PATH: Final[Path] = (
    Path(__file__).resolve().parent / "fixtures" / "capacities_openapi_v2.json"
)


@dataclass(frozen=True)
class _RecordedRequest:
    method: str
    path: str
    query: dict[str, str]
    headers: dict[str, str]
    json_body: dict[str, object] | None


def _load_openapi_fixture() -> dict[str, object]:
    raw: object = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return raw


def _assert_query_params_conform(
    operation: dict[str, object],
    req: _RecordedRequest,
) -> None:
    params = operation.get("parameters", [])
    assert isinstance(params, list)
    allowed_query: set[str] = set()
    for param in params:
        assert isinstance(param, dict)
        if param.get("in") != "query":
            continue
        p_name = str(param["name"])
        allowed_query.add(p_name)
        if param.get("required") is True:
            assert p_name in req.query, f"Missing required query param '{p_name}' on {req.path}."
        if p_name in req.query and "enum" in param:
            enum_vals = param["enum"]
            assert isinstance(enum_vals, list)
            assert req.query[p_name] in enum_vals
    for q_key in req.query:
        assert q_key in allowed_query, f"Undeclared query param '{q_key}' on {req.path}."


def _assert_body_conforms(
    operation: dict[str, object],
    req: _RecordedRequest,
) -> None:
    body_spec = operation.get("requestBody")
    if body_spec is None:
        assert req.json_body is None
        return
    assert isinstance(body_spec, dict)
    assert req.json_body is not None, f"Missing JSON body for {req.method} {req.path}."
    required_fields = body_spec.get("required", [])
    props = body_spec.get("properties", {})
    assert isinstance(required_fields, list)
    assert isinstance(props, dict)
    for field_name in required_fields:
        assert field_name in req.json_body, (
            f"Missing required JSON body field '{field_name}' on {req.method} {req.path}."
        )
    if body_spec.get("additionalProperties") is False:
        for key in req.json_body:
            assert key in props, (
                f"Undeclared JSON body field '{key}' on {req.method} {req.path} "
                f"(allowed: {sorted(props)})."
            )


def _assert_request_conforms_to_openapi(
    spec: dict[str, object],
    req: _RecordedRequest,
) -> None:
    info = spec["info"]
    assert isinstance(info, dict)
    assert req.headers.get("x-capacities-api-version") == str(info["version"])
    assert req.headers.get("authorization", "").startswith("Bearer ")
    assert req.method != "DELETE"

    paths = spec["paths"]
    assert isinstance(paths, dict)
    assert req.path in paths, f"Route {req.path} not declared in live OpenAPI v2 fixture."
    path_item = paths[req.path]
    assert isinstance(path_item, dict)
    method_key = req.method.lower()
    assert method_key in path_item, f"Method {req.method} not declared for {req.path}."
    operation = path_item[method_key]
    assert isinstance(operation, dict)
    _assert_query_params_conform(operation, req)
    _assert_body_conforms(operation, req)


def _make_sample_dossier(dossier_id: str = "DOS-CAP-01") -> EpistemicDossier:
    evidence_bytes = b"Capacities API v2 enforces non-destructive markdown draft creation."
    sha = compute_sha256_hex(evidence_bytes)
    uri = f"cas://sha256/{sha}"
    receipt = ArtifactWriteReceipt(
        artifact_uri=uri,
        sha256_hex=sha,
        size_bytes=len(evidence_bytes),
        media_type="text/plain",
    )
    span = ProvenanceSpan(
        artifact_uri=uri,
        artifact_sha256=sha,
        start_byte=0,
        end_byte=len(evidence_bytes),
    )
    claim = SynthesizedClaim(
        claim_id="CLM-CAP-01",
        statement="Capacities v2 supports non-destructive markdown object drafts.",
        confidence=0.95,
        provenance_spans=(span,),
    )
    verdict = FalsificationVerdict(
        claim_id="CLM-CAP-01",
        reviewer_model="anthropic:claude-sonnet-4-6",
        outcome=ClaimDisposition.SUPPORTED,
        rationale="Archived bytes directly corroborate non-destructive draft support.",
    )
    return EpistemicDossier(
        dossier_id=dossier_id,
        query="Capacities REST API 2.0 draft posture",
        synthesizer_model="google:gemini-3.8-flash",
        falsifier_model="anthropic:claude-sonnet-4-6",
        archived_artifacts=(receipt,),
        claims=(claim,),
        verdicts=(verdict,),
    )


def _decode_json_body(request: httpx.Request) -> dict[str, object] | None:
    if not request.content:
        return None
    decoded: object = json.loads(request.content.decode("utf-8"))
    assert isinstance(decoded, dict)
    return decoded


def _handle_v2_write_routes(
    request: httpx.Request,
    body: dict[str, object] | None,
    fail_first_post: list[bool] | None,
) -> httpx.Response | None:
    if request.method == "POST" and request.url.path == "/blocks/daily-note/append":
        if fail_first_post and fail_first_post[0]:
            fail_first_post[0] = False
            return httpx.Response(503, json={"error": "temporary upstream outage"})
        assert body is not None
        assert "#augur-draft" in str(body.get("markdown", ""))
        assert "Idempotency-Key" in request.headers
        return httpx.Response(200, content=b"")
    if request.method == "POST" and request.url.path == "/object/markdown":
        if fail_first_post and fail_first_post[0]:
            fail_first_post[0] = False
            return httpx.Response(503, json={"error": "temporary upstream outage"})
        assert body is not None
        md_text = str(body.get("markdown", ""))
        assert md_text.startswith("---\n")
        assert "#augur-draft" in md_text
        assert str(body.get("structureId", "")).strip() != ""
        assert "Idempotency-Key" in request.headers
        return httpx.Response(
            200,
            json={
                "id": "draft-obj-777",
                "structureId": str(body["structureId"]),
                "collections": [],
                "properties": {"title": {"type": "title", "title": {"value": "Draft"}}},
            },
        )
    if request.method == "PATCH" and request.url.path == "/object/markdown":
        assert body is not None
        md_text = str(body.get("markdown", ""))
        assert md_text.startswith("---\n")
        return httpx.Response(
            200,
            json={
                "id": str(body["id"]),
                "structureId": "RootPage",
                "collections": [],
                "properties": {"title": {"type": "title", "title": {"value": "Patched"}}},
            },
        )
    return None


def _handle_v2_read_routes(
    request: httpx.Request,
    space_id: str,
    object_revision: str,
) -> httpx.Response | None:
    static_reads: dict[tuple[str, str], dict[str, object]] = {
        ("GET", "/space"): {"id": space_id, "title": "Research Lab"},
        ("GET", "/space/structures"): {
            "structures": [
                {
                    "id": "RootPage",
                    "title": "Page",
                    "pluralName": "Pages",
                    "propertyDefinitions": [],
                    "labelColor": "#3366ff",
                    "collections": [],
                }
            ]
        },
        ("POST", "/objects/search"): {
            "results": [
                {
                    "id": "obj-101",
                    "structureId": "RootPage",
                    "title": "Quantum Error Correction Notes",
                }
            ]
        },
        ("GET", "/objects/time"): {
            "results": [
                {
                    "id": "obj-101",
                    "structureId": "RootPage",
                    "title": "Quantum Error Correction Notes",
                }
            ],
            "nextCursor": None,
            "hasMore": False,
        },
    }
    matched = static_reads.get((request.method, request.url.path))
    if matched is not None:
        return httpx.Response(200, json=matched)
    if (request.method, request.url.path) == ("GET", "/object/markdown"):
        obj_id = request.url.params.get("id", "obj-101")
        return httpx.Response(
            200,
            json={
                "id": obj_id,
                "structureId": "RootPage",
                "markdown": "# Quantum Error Correction Notes\n\nFull threshold theorem notes.",
            },
        )
    if (request.method, request.url.path) == ("GET", "/object"):
        obj_id = request.url.params.get("id", "obj-101")
        props: dict[str, object] = {
            "title": {"type": "title", "title": {"value": "Quantum Error Correction Notes"}},
        }
        if object_revision:
            props["lastUpdatedAt"] = {
                "type": "lastUpdatedAt",
                "lastUpdatedAt": {"value": object_revision},
            }
        return httpx.Response(
            200,
            json={"id": obj_id, "structureId": "RootPage", "collections": [], "properties": props},
        )
    return None


def _build_mock_capacities_transport(
    recorded: list[_RecordedRequest],
    *,
    space_id: str = "space-alpha",
    object_revision: str = "2026-12-14T20:00:00.000Z",
    fail_first_post: list[bool] | None = None,
) -> httpx.MockTransport:
    spec = _load_openapi_fixture()

    def _handler(request: httpx.Request) -> httpx.Response:
        body = _decode_json_body(request)
        rec = _RecordedRequest(
            method=request.method,
            path=request.url.path,
            query=dict(request.url.params),
            headers={k.lower(): v for k, v in request.headers.items()},
            json_body=body,
        )
        recorded.append(rec)
        _assert_request_conforms_to_openapi(spec, rec)

        read_resp = _handle_v2_read_routes(request, space_id, object_revision)
        if read_resp is not None:
            return read_resp
        write_resp = _handle_v2_write_routes(request, body, fail_first_post)
        if write_resp is not None:
            return write_resp
        return httpx.Response(404, json={"error": "unknown route"})

    return httpx.MockTransport(_handler)


async def _assert_draft_publish_defaults_and_idempotency(
    cfg: CapacitiesConnectorConfig,
    state_store: LocalSqliteStateStore,
    secret_prov: EnvVarSecretProvider,
    client: httpx.AsyncClient,
    recorded: list[_RecordedRequest],
) -> None:
    dossier = _make_sample_dossier()
    with pytest.raises(httpx.HTTPStatusError):
        await publish_dossier_to_capacities(
            dossier,
            cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            http_client=client,
        )

    first_daily = await publish_dossier_to_capacities(
        dossier,
        cfg,
        state_store=state_store,
        secret_provider=secret_prov,
        http_client=client,
    )
    assert first_daily.deduplicated is False
    assert first_daily.endpoint_used == "/blocks/daily-note/append"

    daily_posts_before = sum(
        1 for r in recorded if r.method == "POST" and r.path == "/blocks/daily-note/append"
    )
    second_daily = await publish_dossier_to_capacities(
        dossier,
        cfg,
        state_store=state_store,
        secret_provider=secret_prov,
        http_client=client,
    )
    daily_posts_after = sum(
        1 for r in recorded if r.method == "POST" and r.path == "/blocks/daily-note/append"
    )
    assert second_daily.deduplicated is True
    assert daily_posts_after == daily_posts_before

    with pytest.raises(ValueError, match="structure_id"):
        await publish_dossier_to_capacities(
            dossier,
            cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            target_mode=CapacitiesDraftMode.MARKDOWN_OBJECT,
            http_client=client,
        )
    assert state_store.list_namespace_keys("capacities_v2_draft_watermarks") == (
        first_daily.correlation_key,
    )

    md_pub = await publish_dossier_to_capacities(
        dossier,
        cfg,
        state_store=state_store,
        secret_provider=secret_prov,
        target_mode=CapacitiesDraftMode.MARKDOWN_OBJECT,
        structure_id="RootPage",
        http_client=client,
    )
    assert md_pub.deduplicated is False
    assert md_pub.remote_object_id == "draft-obj-777"
    assert md_pub.endpoint_used == "/object/markdown"


async def test_capacities_ingest_and_idempotent_draft_publish(tmp_path: Path) -> None:
    """Plane A uses GET /objects/time + /object/markdown; Plane B defaults to daily_note_append."""
    recorded: list[_RecordedRequest] = []
    fail_flag = [True]
    transport = _build_mock_capacities_transport(recorded, fail_first_post=fail_flag)
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret-99"})
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "cap_state.db"))
    cfg = CapacitiesConnectorConfig.from_unclamped(
        space_id="space-alpha",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
        timeout_sec=99,
    )
    assert cfg.timeout_sec == 30
    assert cfg.api_version == "1.0.0"
    assert cfg.default_structure_id is None
    assert cfg.default_range_from == "1970-01-01T00:00:00.000Z"
    assert "cap-v2-secret-99" not in cfg.model_dump_json()

    async with httpx.AsyncClient(transport=transport) as client:
        connector = CapacitiesConnector(
            cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            http_client=client,
        )
        assert isinstance(connector, ConnectorPort)
        assert connector.connector_id == "capacities"

        envelopes = await connector.ingest_batch(limit=10)
        assert len(envelopes) == 1
        rehydrated = CapacitiesObjectRecord.from_core_event(envelopes[0].core_event)
        assert rehydrated.space_id == "space-alpha"
        assert rehydrated.object_id == "obj-101"
        assert rehydrated.structure_type == "RootPage"
        assert rehydrated.title == "Quantum Error Correction Notes"
        assert "Full threshold theorem notes." in rehydrated.markdown_excerpt
        assert any(r.method == "GET" and r.path == "/objects/time" for r in recorded)
        assert any(r.method == "GET" and r.path == "/object/markdown" for r in recorded)
        assert all(
            r.headers.get("authorization") == "Bearer cap-v2-secret-99"
            and r.headers.get("x-capacities-api-version") == "1.0.0"
            for r in recorded
        )
        await _assert_draft_publish_defaults_and_idempotency(
            cfg,
            state_store,
            secret_prov,
            client,
            recorded,
        )


async def _await_bound_result(result_or_coro: object) -> object:
    assert isinstance(result_or_coro, Awaitable)
    assert inspect.isawaitable(result_or_coro)
    awaited: object = await result_or_coro
    return awaited


async def _exercise_bound_capabilities(
    connector: CapacitiesConnector,
    recorded: list[_RecordedRequest],
) -> None:
    bound = connector.bind_capabilities()
    by_name = {b.spec.name: b.handler for b in bound}
    _ = build_posture_scoped_toolset(bound, session_ceiling=MutationPosture.DRAFT_ONLY)

    spaces_res = await _await_bound_result(by_name["capacities_list_spaces"]())
    assert isinstance(spaces_res, dict) and spaces_res.get("id") == "space-alpha"

    structs_res = await _await_bound_result(by_name["capacities_list_structures"]())
    assert isinstance(structs_res, dict) and "structures" in structs_res

    search_res = await _await_bound_result(
        by_name["capacities_search_objects"](query="Quantum", limit=5, structure_id="RootPage")
    )
    assert isinstance(search_res, dict)

    objs_res = await _await_bound_result(
        by_name["capacities_read_objects"](object_ids=["obj-101"], include_metadata=True)
    )
    assert isinstance(objs_res, dict)
    assert any(r.method == "GET" and r.path == "/object" for r in recorded)
    assert any(r.method == "GET" and r.path == "/object/markdown" for r in recorded)

    dossier_json = _make_sample_dossier().model_dump_json()
    draft_res = await _await_bound_result(
        by_name["capacities_publish_draft"](dossier_json=dossier_json)
    )
    assert isinstance(draft_res, CapacitiesDraftPublishReceipt)
    assert draft_res.deduplicated is False
    assert draft_res.endpoint_used == "/blocks/daily-note/append"

    with pytest.raises(CasConflictError, match="revision"):
        await _await_bound_result(
            by_name["capacities_patch_object"](
                object_id="obj-101",
                markdown_body="Updated content",
                expected_revision="2025-01-01T00:00:00.000Z",
            )
        )
    assert not any(r.method == "PATCH" for r in recorded)

    patch_res = await _await_bound_result(
        by_name["capacities_patch_object"](
            object_id="obj-101",
            markdown_body="Updated content",
            expected_revision="2026-12-14T20:00:00.000Z",
        )
    )
    assert isinstance(patch_res, dict)
    assert any(r.method == "PATCH" and r.path == "/object/markdown" for r in recorded)
    assert not any(r.method == "DELETE" for r in recorded)


async def test_capacities_structural_omission_of_delete_and_bound_capabilities(
    tmp_path: Path,
) -> None:
    """CapacitiesConnector omits DELETE, verifies space_id, and enforces revision guard on PATCH."""
    recorded: list[_RecordedRequest] = []
    transport = _build_mock_capacities_transport(recorded)
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret"})
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "cap_caps.db"))
    cfg = CapacitiesConnectorConfig(
        space_id="space-alpha",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
        default_structure_id="RootPage",
    )

    public_attrs = [name for name in dir(CapacitiesConnector) if not name.startswith("_")]
    assert not any("delete" in name.lower() or "remove" in name.lower() for name in public_attrs)

    async with httpx.AsyncClient(transport=transport) as client:
        connector = CapacitiesConnector(
            cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            http_client=client,
        )
        specs = connector.capability_specs()
        assert not any("delete" in s.name for s in specs)
        ranks = {s.name: s.posture_rank for s in specs}
        assert ranks == {
            "capacities_list_spaces": 0,
            "capacities_list_structures": 0,
            "capacities_search_objects": 0,
            "capacities_read_objects": 0,
            "capacities_publish_draft": 1,
            "capacities_patch_object": 2,
        }
        await _exercise_bound_capabilities(connector, recorded)


async def test_capacities_space_mismatch_and_missing_revision_fail_closed(tmp_path: Path) -> None:
    """GET /space id mismatch and absent remote revision fail closed without mutating."""
    recorded: list[_RecordedRequest] = []
    transport = _build_mock_capacities_transport(
        recorded,
        space_id="space-other",
        object_revision="",
    )
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret"})
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "mismatch.db"))
    cfg = CapacitiesConnectorConfig(
        space_id="space-alpha",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
    )
    async with httpx.AsyncClient(transport=transport) as client:
        connector = CapacitiesConnector(
            cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            http_client=client,
        )
        by_name = {b.spec.name: b.handler for b in connector.bind_capabilities()}
        with pytest.raises(ValueError, match="space_id"):
            await _await_bound_result(by_name["capacities_list_spaces"]())
        with pytest.raises(ValueError, match="space_id"):
            await connector.ingest_batch(limit=5)
        with pytest.raises(CasConflictError, match="revision"):
            await _await_bound_result(
                by_name["capacities_patch_object"](
                    object_id="obj-101",
                    markdown_body="---\ntitle: Blocked\n---\n",
                    expected_revision="rev-1",
                )
            )
        assert not any(r.method == "PATCH" for r in recorded)


async def test_capacities_ingest_uses_seeded_operational_watermark(tmp_path: Path) -> None:
    """ingest_batch seeds range[from] from OperationalStatePort watermark when present."""
    recorded: list[_RecordedRequest] = []
    transport = _build_mock_capacities_transport(recorded)
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret"})
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "wm_ingest.db"))
    state_store.put_state_cas(
        "capacities_v2_ingest_watermarks",
        "space-alpha",
        json.dumps({"last_updated_from": "2026-12-10T00:00:00.000Z"}).encode("utf-8"),
        expected_version=0,
        updated_at_epoch_ms=1_700_000_000_000,
    )
    cfg = CapacitiesConnectorConfig(
        space_id="space-alpha",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
    )
    async with httpx.AsyncClient(transport=transport) as client:
        connector = CapacitiesConnector(
            cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            http_client=client,
        )
        envelopes = await connector.ingest_batch(limit=5)
        assert len(envelopes) == 1
    time_reqs = [r for r in recorded if r.method == "GET" and r.path == "/objects/time"]
    assert len(time_reqs) == 1
    assert time_reqs[0].query.get("mode") == "lastUpdated"
    assert time_reqs[0].query.get("range[from]") == "2026-12-10T00:00:00.000Z"


class _ConfigurableRacingStateStore:
    """Simulated OperationalStatePort injecting N concurrent CAS conflicts with a chosen status."""

    def __init__(
        self,
        inner: LocalSqliteStateStore,
        *,
        winner_status: Literal["published", "in_flight", "failed"] = "published",
        remote_object_id: str = "winner-obj-999",
        conflict_budget: int = 1,
    ) -> None:
        self._inner = inner
        self._winner_status = winner_status
        self._remote_object_id = remote_object_id
        self._conflicts_remaining = conflict_budget

    def get_state(self, namespace: str, state_key: str) -> VersionedStateRecord | None:
        return self._inner.get_state(namespace, state_key)

    def put_state_cas(
        self,
        namespace: str,
        state_key: str,
        payload_bytes: bytes,
        *,
        expected_version: int,
        updated_at_epoch_ms: int,
        spill_artifact_uri: str | None = None,
    ) -> VersionedStateRecord:
        if self._conflicts_remaining > 0:
            self._conflicts_remaining -= 1
            existing = self._inner.get_state(namespace, state_key)
            base_ver = existing.version if existing is not None else 0
            winner_json = json.dumps(
                {
                    "status": self._winner_status,
                    "remote_object_id": self._remote_object_id,
                    "endpoint_used": "/blocks/daily-note/append",
                }
            ).encode("utf-8")
            self._inner.put_state_cas(
                namespace,
                state_key,
                winner_json,
                expected_version=base_ver,
                updated_at_epoch_ms=updated_at_epoch_ms,
                spill_artifact_uri=spill_artifact_uri,
            )
            msg = "Simulated concurrent writer won CAS race."
            raise CasConflictError(msg)
        return self._inner.put_state_cas(
            namespace,
            state_key,
            payload_bytes,
            expected_version=expected_version,
            updated_at_epoch_ms=updated_at_epoch_ms,
            spill_artifact_uri=spill_artifact_uri,
        )

    def list_namespace_keys(self, namespace: str, *, limit: int = 100) -> tuple[str, ...]:
        _ = self._conflicts_remaining
        return self._inner.list_namespace_keys(namespace, limit=limit)


async def test_capacities_cas_race_returns_deduplicated_winner(tmp_path: Path) -> None:
    """Concurrent CasConflictError resolves cleanly to the winning published receipt."""
    recorded: list[_RecordedRequest] = []
    transport = _build_mock_capacities_transport(recorded)
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret"})
    base_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "race.db"))
    racing_store = _ConfigurableRacingStateStore(base_store)
    cfg = CapacitiesConnectorConfig(
        space_id="space-alpha",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
    )

    async with httpx.AsyncClient(transport=transport) as client:
        receipt = await publish_dossier_to_capacities(
            _make_sample_dossier(),
            cfg,
            state_store=racing_store,
            secret_provider=secret_prov,
            http_client=client,
        )
    assert receipt.deduplicated is True
    assert receipt.remote_object_id == "winner-obj-999"
    assert recorded == []


async def _assert_non_http_failures_roll_back_in_flight_watermark(
    tmp_path: Path,
    cfg: CapacitiesConnectorConfig,
    secret_prov: EnvVarSecretProvider,
) -> None:
    failure_modes: list[str] = ["timeout", "invalid_json", "cancelled", "ok"]

    def _fault_handler(_request: httpx.Request) -> httpx.Response:
        mode = failure_modes.pop(0)
        if mode == "timeout":
            raise TimeoutError("simulated upstream timeout")
        if mode == "invalid_json":
            return httpx.Response(200, content=b"not-valid-json")
        if mode == "cancelled":
            raise asyncio.CancelledError("simulated cancellation")
        return httpx.Response(200, json={"id": "draft-recovered-01", "status": "created"})

    fault_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "fault_rollback.db"))
    dossier = _make_sample_dossier("DOS-CAP-ROLLBACK")
    async with httpx.AsyncClient(transport=httpx.MockTransport(_fault_handler)) as client:
        with pytest.raises(TimeoutError):
            await publish_dossier_to_capacities(
                dossier,
                cfg,
                state_store=fault_store,
                secret_provider=secret_prov,
                http_client=client,
            )
        with pytest.raises(ValidationError):
            await publish_dossier_to_capacities(
                dossier,
                cfg,
                state_store=fault_store,
                secret_provider=secret_prov,
                http_client=client,
            )
        with pytest.raises(asyncio.CancelledError):
            await publish_dossier_to_capacities(
                dossier,
                cfg,
                state_store=fault_store,
                secret_provider=secret_prov,
                http_client=client,
            )
        recovered = await publish_dossier_to_capacities(
            dossier,
            cfg,
            state_store=fault_store,
            secret_provider=secret_prov,
            http_client=client,
        )
    assert recovered.deduplicated is False
    assert recovered.remote_object_id == "draft-recovered-01"


async def test_capacities_cas_conflict_and_base_exception_rollback(tmp_path: Path) -> None:
    """in_flight CAS conflicts fail closed, failed conflicts retry, BaseException rolls back."""
    recorded: list[_RecordedRequest] = []
    transport = _build_mock_capacities_transport(recorded)
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret"})
    cfg = CapacitiesConnectorConfig(
        space_id="space-alpha",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
        default_structure_id="RootPage",
    )

    in_flight_base = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "in_flight.db"))
    in_flight_race = _ConfigurableRacingStateStore(
        in_flight_base,
        winner_status="in_flight",
        remote_object_id="pending",
        conflict_budget=1,
    )
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(CasConflictError):
            await publish_dossier_to_capacities(
                _make_sample_dossier("DOS-INFLIGHT"),
                cfg,
                state_store=in_flight_race,
                secret_provider=secret_prov,
                http_client=client,
            )
        with pytest.raises(CasConflictError):
            await publish_dossier_to_capacities(
                _make_sample_dossier("DOS-INFLIGHT"),
                cfg,
                state_store=in_flight_base,
                secret_provider=secret_prov,
                http_client=client,
            )
    assert recorded == []

    failed_base = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "failed_retry.db"))
    failed_race = _ConfigurableRacingStateStore(
        failed_base,
        winner_status="failed",
        remote_object_id="failed",
        conflict_budget=2,
    )
    async with httpx.AsyncClient(transport=transport) as client:
        retried_receipt = await publish_dossier_to_capacities(
            _make_sample_dossier("DOS-RETRY"),
            cfg,
            state_store=failed_race,
            secret_provider=secret_prov,
            target_mode=CapacitiesDraftMode.MARKDOWN_OBJECT,
            http_client=client,
        )
    assert retried_receipt.deduplicated is False
    assert retried_receipt.remote_object_id == "draft-obj-777"

    exhausted_base = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "exhausted.db"))
    exhausted_race = _ConfigurableRacingStateStore(
        exhausted_base,
        winner_status="failed",
        remote_object_id="failed",
        conflict_budget=6,
    )
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(CasConflictError):
            await publish_dossier_to_capacities(
                _make_sample_dossier("DOS-EXHAUST"),
                cfg,
                state_store=exhausted_race,
                secret_provider=secret_prov,
                http_client=client,
            )

    await _assert_non_http_failures_roll_back_in_flight_watermark(tmp_path, cfg, secret_prov)


def _build_malformed_wire_transport(raw_paths: list[bytes]) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        raw_paths.append(request.url.raw_path)
        if (request.method, request.url.path) == ("GET", "/space"):
            return httpx.Response(200, json={"id": "space-alpha", "title": "Lab"})
        if (request.method, request.url.path) == ("GET", "/objects/time"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"id": None, "title": "Null ID"},
                        {"id": 404, "title": "Numeric ID"},
                        {"id": True, "title": "Bool ID"},
                        {"id": "   ", "title": "Blank ID"},
                        {"id": "../traversal", "title": "Traversal ID"},
                        {"id": "obj-valid", "structureId": None, "title": "Strict Wire Title"},
                    ],
                    "nextCursor": None,
                    "hasMore": False,
                },
            )
        if (request.method, request.url.path) == ("GET", "/object/markdown"):
            return httpx.Response(
                200,
                json={
                    "id": "obj-valid",
                    "structureId": None,
                    "markdown": None,
                },
            )
        if (request.method, request.url.path) == ("GET", "/object"):
            return httpx.Response(
                200,
                json={
                    "id": request.url.params.get("id", "obj-valid"),
                    "structureId": "RootPage",
                    "collections": [],
                    "properties": {
                        "lastUpdatedAt": {
                            "type": "lastUpdatedAt",
                            "lastUpdatedAt": {"value": "rev-strict-1"},
                        }
                    },
                },
            )
        if (request.method, request.url.path) == ("PATCH", "/object/markdown"):
            return httpx.Response(200, json={"id": "obj-valid", "status": "patched"})
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(_handler)


async def test_capacities_strict_wire_strings_and_path_origin_guards(tmp_path: Path) -> None:
    """Rejects None/non-string wire scalars, traversal object IDs, and uninjected HTTP URLs."""
    raw_paths: list[bytes] = []
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret"})
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "wire_guard.db"))
    http_cfg = CapacitiesConnectorConfig(
        space_id="space-alpha",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
        base_url="http://capacities.test.internal",
    )

    uninjected_connector = CapacitiesConnector(
        http_cfg,
        state_store=state_store,
        secret_provider=secret_prov,
    )
    with pytest.raises(ValueError, match="https"):
        await uninjected_connector.ingest_batch(limit=1)

    async with httpx.AsyncClient(transport=_build_malformed_wire_transport(raw_paths)) as client:
        connector = CapacitiesConnector(
            http_cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            http_client=client,
        )
        envelopes = await connector.ingest_batch(limit=10)
        assert len(envelopes) == 1
        rec = CapacitiesObjectRecord.from_core_event(envelopes[0].core_event)
        assert rec.object_id == "obj-valid"
        assert rec.space_id == "space-alpha"
        assert rec.structure_type == "object"
        assert rec.title == "Strict Wire Title"
        assert rec.markdown_excerpt == ""

        by_name = {b.spec.name: b.handler for b in connector.bind_capabilities()}
        for bad_id in ("../spaces", "obj/sub", "obj\\sub", ".", "..", "..%2Fspaces"):
            with pytest.raises(ValueError, match="single non-dot"):
                await _await_bound_result(
                    by_name["capacities_patch_object"](
                        object_id=bad_id,
                        markdown_body="Blocked",
                        expected_revision="rev-strict-1",
                    )
                )
            with pytest.raises(ValueError, match="single non-dot"):
                await _await_bound_result(by_name["capacities_read_objects"](object_ids=[bad_id]))

        patched = await _await_bound_result(
            by_name["capacities_patch_object"](
                object_id="obj:101?admin=1#frag",
                markdown_body="Encoded",
                expected_revision="rev-strict-1",
            )
        )
        assert isinstance(patched, dict)
        assert any(b"/object?id=" in raw for raw in raw_paths)
        assert b"/object/markdown" in raw_paths


@given(raw_timeout=st.integers(min_value=0, max_value=500))
def test_capacities_config_timeout_clamping_property(raw_timeout: int) -> None:
    """CapacitiesConnectorConfig.from_unclamped clamps arbitrary timeouts into [1, 30]s."""
    cfg = CapacitiesConnectorConfig.from_unclamped(
        space_id="space-prop",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
        timeout_sec=raw_timeout,
    )
    assert 1 <= cfg.timeout_sec <= 30
    assert cfg.api_version == "1.0.0"


def _build_broken_dossier_payloads(base_dossier: EpistemicDossier) -> tuple[object, ...]:
    verdict_missing = base_dossier.model_dump(mode="json")
    verdict_missing["verdicts"] = []

    provenance_broken = base_dossier.model_dump(mode="json")
    claims_list = provenance_broken["claims"]
    assert isinstance(claims_list, list) and isinstance(claims_list[0], dict)
    spans_list = claims_list[0]["provenance_spans"]
    assert isinstance(spans_list, list) and isinstance(spans_list[0], dict)
    spans_list[0]["artifact_sha256"] = "0" * 64

    oversized_dict = base_dossier.model_dump(mode="json")
    oversized_dict["extra_blob"] = "x" * 262_200

    return (
        "x",
        "{not-json",
        "{}",
        " " * 262_145 + base_dossier.model_dump_json(),
        json.dumps(verdict_missing),
        verdict_missing,
        json.dumps(provenance_broken),
        provenance_broken,
        oversized_dict,
        {"dossier_id": object()},
    )


async def _assert_bound_publish_rejects_without_cas_or_http(
    publish_handler: object,
    state_store: LocalSqliteStateStore,
    recorded: list[_RecordedRequest],
    invalid_payloads: tuple[object, ...],
) -> None:
    assert callable(publish_handler)
    for bad_payload in invalid_payloads:
        with pytest.raises(ValidationError):
            await _await_bound_result(publish_handler(dossier_json=bad_payload))
    assert state_store.list_namespace_keys("capacities_v2_draft_watermarks") == ()
    assert recorded == []


async def test_parse_dossier_wire_payload_polymorphic_and_fail_closed(tmp_path: Path) -> None:
    """capacities_publish_draft accepts model, dict, and JSON str and fails closed (INV-028)."""
    dossier_a = _make_sample_dossier("DOS-WIRE-DICT")
    dossier_b = _make_sample_dossier("DOS-WIRE-STR")
    wire_adapter: TypeAdapter[DossierWirePayload] = TypeAdapter(DossierWirePayload)
    json_adapter: TypeAdapter[DossierWireJson] = TypeAdapter(DossierWireJson)

    assert parse_dossier_wire_payload(dossier_a) is dossier_a
    assert parse_dossier_wire_payload(dossier_a.model_dump_json()) == dossier_a
    assert wire_adapter.validate_python(dossier_a.model_dump(mode="json")) == dossier_a
    assert len(json_adapter.validate_python(dossier_a.model_dump_json())) >= 2

    recorded: list[_RecordedRequest] = []
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret"})
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "wire_inv028.db"))
    cfg = CapacitiesConnectorConfig(
        space_id="space-alpha",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
    )
    async with httpx.AsyncClient(transport=_build_mock_capacities_transport(recorded)) as client:
        connector = CapacitiesConnector(
            cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            http_client=client,
        )
        by_name = {b.spec.name: b.handler for b in connector.bind_capabilities()}
        pub_fn = by_name["capacities_publish_draft"]

        await _assert_bound_publish_rejects_without_cas_or_http(
            pub_fn,
            state_store,
            recorded,
            _build_broken_dossier_payloads(dossier_a),
        )

        run1_dict = await _await_bound_result(
            pub_fn(dossier_json=dossier_a.model_dump(mode="json"))
        )
        assert isinstance(run1_dict, CapacitiesDraftPublishReceipt)
        assert run1_dict.deduplicated is False and run1_dict.cas_version == 2
        assert len(recorded) == 1

        run2_replay = await _await_bound_result(pub_fn(dossier_json=dossier_a.model_dump_json()))
        assert isinstance(run2_replay, CapacitiesDraftPublishReceipt)
        assert run2_replay.deduplicated is True and run2_replay.cas_version == 2
        assert len(recorded) == 1

        run1_str = await _await_bound_result(pub_fn(dossier_json=dossier_b.model_dump_json()))
        assert isinstance(run1_str, CapacitiesDraftPublishReceipt)
        assert run1_str.deduplicated is False and run1_str.cas_version == 2
        assert len(recorded) == 2

        run2_model = await _await_bound_result(pub_fn(dossier_json=dossier_b))
        assert isinstance(run2_model, CapacitiesDraftPublishReceipt)
        assert run2_model.deduplicated is True and run2_model.cas_version == 2
        assert len(recorded) == 2


@settings(deadline=None, max_examples=25)
@given(
    suffix=st.from_regex(r"[A-Z0-9]{2,12}", fullmatch=True),
    statement_text=st.text(
        alphabet=st.characters(codec="utf-8", blacklist_characters="\x00"),
        min_size=4,
        max_size=240,
    ).filter(lambda s: bool(s.strip())),
)
def test_parse_dossier_wire_payload_equivalence_property(
    suffix: str,
    statement_text: str,
) -> None:
    """parse_dossier_wire_payload normalizes model, dict, and JSON str identically (INV-028)."""
    base = _make_sample_dossier(f"DOS-PROP-{suffix}")
    updated_claim = base.claims[0].model_copy(update={"statement": statement_text})
    dossier = base.model_copy(update={"claims": (updated_claim,)})
    adapter: TypeAdapter[DossierWirePayload] = TypeAdapter(DossierWirePayload)

    from_model = parse_dossier_wire_payload(dossier)
    from_str = parse_dossier_wire_payload(dossier.model_dump_json())
    from_dict = parse_dossier_wire_payload(adapter.validate_python(dossier.model_dump(mode="json")))
    assert from_model is dossier
    assert from_str == dossier
    assert from_dict == dossier
