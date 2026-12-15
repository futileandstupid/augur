"""Verification suite for Capacities REST API 2.0 Dual-Plane Connector (INV-006..013)."""

import asyncio
import inspect
import json
from collections.abc import Awaitable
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
from hypothesis import given
from hypothesis import strategies as st
from jezz.guards import ContainedPath
from jezz.secrets import EnvVarSecretProvider
from pydantic import ValidationError

from augur.connectors import (
    CapacitiesConnector,
    CapacitiesConnectorConfig,
    CapacitiesDraftMode,
    CapacitiesDraftPublishReceipt,
    CapacitiesObjectRecord,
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

_STATIC_ROUTES: Final[dict[tuple[str, str], dict[str, object]]] = {
    ("GET", "/spaces"): {"spaces": [{"id": "space-alpha", "title": "Research Lab"}]},
    ("POST", "/search"): {
        "results": [
            {
                "id": "obj-101",
                "spaceId": "space-alpha",
                "structureId": "page",
                "title": "Quantum Error Correction Notes",
                "snippet": "Threshold theorem overview.",
            }
        ]
    },
    ("GET", "/objects"): {
        "objects": [
            {
                "id": "obj-101",
                "spaceId": "space-alpha",
                "structureId": "page",
                "title": "Quantum Error Correction Notes",
                "markdown": "Full threshold theorem notes.",
                "lastUpdated": "2026-12-14T20:00:00.000Z",
            }
        ]
    },
}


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


def _handle_draft_post(
    request: httpx.Request,
    fail_first_post: list[bool] | None,
) -> httpx.Response:
    if fail_first_post and fail_first_post[0]:
        fail_first_post[0] = False
        return httpx.Response(503, json={"error": "temporary upstream outage"})
    body = json.loads(request.content.decode("utf-8"))
    assert "#augur-draft" in str(body.get("mdText", ""))
    return httpx.Response(200, json={"id": "draft-obj-777", "status": "created"})


def _build_mock_capacities_transport(
    recorded: list[tuple[str, str, str]],
    *,
    fail_first_post: list[bool] | None = None,
) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        recorded.append(
            (request.method, request.url.path, request.headers.get("Authorization", ""))
        )
        static_payload = _STATIC_ROUTES.get((request.method, request.url.path))
        if static_payload is not None:
            return httpx.Response(200, json=static_payload)
        if request.method == "POST" and request.url.path in {
            "/object/markdown",
            "/blocks/daily-note/append",
        }:
            return _handle_draft_post(request, fail_first_post)
        if request.method == "PATCH" and request.url.path.startswith("/objects/"):
            return httpx.Response(200, json={"id": "obj-101", "status": "patched"})
        return httpx.Response(404, json={"error": "unknown route"})

    return httpx.MockTransport(_handler)


async def test_capacities_ingest_and_idempotent_draft_publish(tmp_path: Path) -> None:
    """Plane A normalizes ValidatedCoreEnvelopes; Plane B deduplicates draft publish via CAS."""
    recorded: list[tuple[str, str, str]] = []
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
        assert rehydrated.title == "Quantum Error Correction Notes"
        assert all(auth == "Bearer cap-v2-secret-99" for _, _, auth in recorded)

        dossier = _make_sample_dossier()
        with pytest.raises(httpx.HTTPStatusError):
            await publish_dossier_to_capacities(
                dossier,
                cfg,
                state_store=state_store,
                secret_provider=secret_prov,
                http_client=client,
            )

        first_pub = await publish_dossier_to_capacities(
            dossier,
            cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            http_client=client,
        )
        assert first_pub.deduplicated is False
        assert first_pub.remote_object_id == "draft-obj-777"
        assert first_pub.endpoint_used == "/object/markdown"

        post_count_before_retry = sum(
            1 for m, p, _ in recorded if m == "POST" and p == "/object/markdown"
        )
        second_pub = await publish_dossier_to_capacities(
            dossier,
            cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            http_client=client,
        )
        post_count_after_retry = sum(
            1 for m, p, _ in recorded if m == "POST" and p == "/object/markdown"
        )
        assert second_pub.deduplicated is True
        assert second_pub.remote_object_id == "draft-obj-777"
        assert post_count_after_retry == post_count_before_retry

        daily_pub = await publish_dossier_to_capacities(
            dossier,
            cfg,
            state_store=state_store,
            secret_provider=secret_prov,
            target_mode=CapacitiesDraftMode.DAILY_NOTE_APPEND,
            http_client=client,
        )
        assert daily_pub.deduplicated is False
        assert daily_pub.endpoint_used == "/blocks/daily-note/append"


async def _await_bound_result(result_or_coro: object) -> object:
    assert isinstance(result_or_coro, Awaitable)
    assert inspect.isawaitable(result_or_coro)
    awaited: object = await result_or_coro
    return awaited


async def test_capacities_structural_omission_of_delete_and_bound_capabilities(
    tmp_path: Path,
) -> None:
    """CapacitiesConnector omits DELETE methods and binds read, draft, and gated-write tools."""
    recorded: list[tuple[str, str, str]] = []
    transport = _build_mock_capacities_transport(recorded)
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret"})
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "cap_caps.db"))
    cfg = CapacitiesConnectorConfig(
        space_id="space-alpha",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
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
        assert ranks["capacities_list_spaces"] == 0
        assert ranks["capacities_search_objects"] == 0
        assert ranks["capacities_read_objects"] == 0
        assert ranks["capacities_publish_draft"] == 1
        assert ranks["capacities_patch_object"] == 2

        bound = connector.bind_capabilities()
        by_name = {b.spec.name: b.handler for b in bound}
        _ = build_posture_scoped_toolset(bound, session_ceiling=MutationPosture.DRAFT_ONLY)

        spaces_res = await _await_bound_result(by_name["capacities_list_spaces"]())
        assert isinstance(spaces_res, dict)
        search_res = await _await_bound_result(
            by_name["capacities_search_objects"](query="Quantum", limit=5)
        )
        assert isinstance(search_res, dict)
        objs_res = await _await_bound_result(
            by_name["capacities_read_objects"](object_ids=["obj-101"])
        )
        assert isinstance(objs_res, dict)

        dossier_json = _make_sample_dossier().model_dump_json()
        draft_res = await _await_bound_result(
            by_name["capacities_publish_draft"](dossier_json=dossier_json)
        )
        assert isinstance(draft_res, CapacitiesDraftPublishReceipt)
        assert draft_res.deduplicated is False

        patch_res = await _await_bound_result(
            by_name["capacities_patch_object"](
                object_id="obj-101",
                markdown_body="Updated content",
            )
        )
        assert isinstance(patch_res, dict)
        assert not any(method == "DELETE" for method, _, _ in recorded)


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
                    "endpoint_used": "/object/markdown",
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
    recorded: list[tuple[str, str, str]] = []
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
    recorded: list[tuple[str, str, str]] = []
    transport = _build_mock_capacities_transport(recorded)
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret"})
    cfg = CapacitiesConnectorConfig(
        space_id="space-alpha",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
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
        if (request.method, request.url.path) == ("GET", "/spaces"):
            return httpx.Response(200, json={"spaces": [{"id": "space-alpha", "title": "Lab"}]})
        if (request.method, request.url.path) == ("POST", "/search"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"id": None, "title": "Null ID"},
                        {"id": 404, "title": "Numeric ID"},
                        {"id": True, "title": "Bool ID"},
                        {"id": "   ", "title": "Blank ID"},
                        {"id": "../traversal", "title": "Traversal ID"},
                        {"id": "obj-valid", "title": "Valid Hit"},
                    ]
                },
            )
        if (request.method, request.url.path) == ("GET", "/objects"):
            return httpx.Response(
                200,
                json={
                    "objects": [
                        {"id": None, "title": "Null Object ID"},
                        {"id": "obj-null-title", "title": None},
                        {"id": "obj-int-title", "title": 123},
                        {"id": "obj-bool-title", "title": False},
                        {
                            "id": "obj-valid",
                            "spaceId": None,
                            "structureId": None,
                            "title": "Strict Wire Title",
                            "markdown": None,
                            "lastUpdated": None,
                        },
                    ]
                },
            )
        if request.method == "PATCH":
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
                    )
                )
            with pytest.raises(ValueError, match="single non-dot"):
                await _await_bound_result(by_name["capacities_read_objects"](object_ids=[bad_id]))

        patched = await _await_bound_result(
            by_name["capacities_patch_object"](
                object_id="obj:101?admin=1#frag",
                markdown_body="Encoded",
            )
        )
        assert isinstance(patched, dict)
        assert b"/objects/obj%3A101%3Fadmin%3D1%23frag" in raw_paths


@given(raw_timeout=st.integers(min_value=0, max_value=500))
def test_capacities_config_timeout_clamping_property(raw_timeout: int) -> None:
    """CapacitiesConnectorConfig.from_unclamped clamps arbitrary timeouts into [1, 30]s."""
    cfg = CapacitiesConnectorConfig.from_unclamped(
        space_id="space-prop",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
        timeout_sec=raw_timeout,
    )
    assert 1 <= cfg.timeout_sec <= 30
