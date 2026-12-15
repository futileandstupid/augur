"""Verification suite for Capacities REST API 2.0 Dual-Plane Connector (INV-006, INV-007)."""

import inspect
import json
from collections.abc import Awaitable
from pathlib import Path
from typing import Final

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


def _make_sample_dossier() -> EpistemicDossier:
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
        dossier_id="DOS-CAP-01",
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


class _RacingStateStore:
    """Simulated OperationalStatePort raising CasConflictError on initial claim."""

    def __init__(self, inner: LocalSqliteStateStore) -> None:
        self._inner = inner
        self._raced = False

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
        if not self._raced:
            self._raced = True
            winner_json = json.dumps(
                {
                    "status": "published",
                    "remote_object_id": "winner-obj-999",
                    "endpoint_used": "/object/markdown",
                }
            ).encode("utf-8")
            self._inner.put_state_cas(
                namespace,
                state_key,
                winner_json,
                expected_version=0,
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
        self._raced = bool(self._raced)
        return self._inner.list_namespace_keys(namespace, limit=limit)


async def test_capacities_cas_race_returns_deduplicated_winner(tmp_path: Path) -> None:
    """Concurrent CasConflictError resolves cleanly to the winning published receipt."""
    recorded: list[tuple[str, str, str]] = []
    transport = _build_mock_capacities_transport(recorded)
    secret_prov = EnvVarSecretProvider(environ={"CAPACITIES_API_TOKEN": "cap-v2-secret"})
    base_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "race.db"))
    racing_store = _RacingStateStore(base_store)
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


@given(raw_timeout=st.integers(min_value=0, max_value=500))
def test_capacities_config_timeout_clamping_property(raw_timeout: int) -> None:
    """CapacitiesConnectorConfig.from_unclamped clamps arbitrary timeouts into [1, 30]s."""
    cfg = CapacitiesConnectorConfig.from_unclamped(
        space_id="space-prop",
        credential_ref=parse_credential_vault_uri("env://CAPACITIES_API_TOKEN"),
        timeout_sec=raw_timeout,
    )
    assert 1 <= cfg.timeout_sec <= 30
