"""Declarative BedrockManifest AWS/local runtime port resolver for Augur gateways (INV-026)."""

from pathlib import Path
from typing import Annotated

from bedrock.aws import DynamoOperationalStateStore, S3ArtifactLake
from bedrock.domain import (
    ArtifactLakePort,
    HybridIndexPort,
    OperationalStatePort,
    load_bedrock_manifest,
)
from bedrock.index import LanceHybridIndex
from bedrock.local import LocalCasArtifactLake, LocalSqliteStateStore
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    ContainedPath,
    InstanceGuard,
    ShortText,
    jezz_callable,
)
from pydantic import BaseModel

type GuardedLakePort = Annotated[ArtifactLakePort, InstanceGuard(ArtifactLakePort)]
type GuardedIndexPort = Annotated[HybridIndexPort, InstanceGuard(HybridIndexPort)]
type GuardedStatePort = Annotated[OperationalStatePort, InstanceGuard(OperationalStatePort)]


class BedrockPortOverrides(BaseModel):
    """Optional caller or test port overrides honored by ``resolve_bedrock_runtime_ports``."""

    model_config = STRICT_FROZEN_CONFIG

    artifact_lake: GuardedLakePort | None = None
    hybrid_index: GuardedIndexPort | None = None
    state_store: GuardedStatePort | None = None


class BedrockRuntimePorts(BaseModel):
    """Resolved Bedrock lake, hybrid index, and operational state ports for Augur gateways."""

    model_config = STRICT_FROZEN_CONFIG

    artifact_lake: GuardedLakePort
    hybrid_index: GuardedIndexPort
    state_store: GuardedStatePort
    is_aws_backed: bool = False


@jezz_callable
def resolve_contained_manifest_path(
    workspace_root: Path,
    raw_target: ShortText,
) -> ContainedPath:
    """Resolve a workspace-relative or absolute manifest path, rejecting ``..`` traversal."""
    cleaned = raw_target.strip()
    if not cleaned:
        msg = "Bedrock manifest path must be non-empty."
        raise ValueError(msg)
    candidate = Path(cleaned)
    if ".." in candidate.parts:
        msg = f"Parent-directory traversal ('..') prohibited in manifest path '{cleaned}'."
        raise ValueError(msg)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        return ContainedPath.from_parts(resolved.parent, resolved.name)
    return ContainedPath.from_parts(workspace_root.resolve(), cleaned)


@jezz_callable
def resolve_bedrock_runtime_ports(
    workspace_root: Path,
    *,
    manifest_path: ShortText | None = None,
    overrides: BedrockPortOverrides | None = None,
) -> BedrockRuntimePorts:
    """Bind local ``.augur`` ports or AWS S3/DynamoDB/LanceDB ports from a ``BedrockManifest``."""
    anchor = workspace_root.resolve()
    ov = overrides if overrides is not None else BedrockPortOverrides()
    if manifest_path is None:
        lake: ArtifactLakePort = (
            ov.artifact_lake
            if ov.artifact_lake is not None
            else LocalCasArtifactLake(ContainedPath.from_parts(anchor, ".augur/lake"))
        )
        index: HybridIndexPort = (
            ov.hybrid_index
            if ov.hybrid_index is not None
            else LanceHybridIndex(
                ContainedPath.from_parts(anchor, ".augur/lance"),
                artifact_lake=lake,
            )
        )
        store: OperationalStatePort = (
            ov.state_store
            if ov.state_store is not None
            else LocalSqliteStateStore(ContainedPath.from_parts(anchor, ".augur/state.db"))
        )
        return BedrockRuntimePorts(
            artifact_lake=lake,
            hybrid_index=index,
            state_store=store,
            is_aws_backed=False,
        )

    manifest_cp = resolve_contained_manifest_path(anchor, manifest_path)
    manifest = load_bedrock_manifest(manifest_cp)
    aws_lake: ArtifactLakePort = (
        ov.artifact_lake
        if ov.artifact_lake is not None
        else S3ArtifactLake(
            manifest.lake.bucket_name,
            key_prefix=manifest.lake.key_prefix,
            region_name=manifest.aws_region,
            timeout_sec=manifest.timeout_sec,
            sse_algorithm=manifest.lake.sse_algorithm,
        )
    )
    aws_index: HybridIndexPort = (
        ov.hybrid_index
        if ov.hybrid_index is not None
        else LanceHybridIndex(
            manifest.index.storage_uri,
            table_name=manifest.index.table_name,
            artifact_lake=aws_lake,
        )
    )
    aws_store: OperationalStatePort = (
        ov.state_store
        if ov.state_store is not None
        else DynamoOperationalStateStore(
            manifest.state.table_name,
            region_name=manifest.aws_region,
            timeout_sec=manifest.timeout_sec,
        )
    )
    return BedrockRuntimePorts(
        artifact_lake=aws_lake,
        hybrid_index=aws_index,
        state_store=aws_store,
        is_aws_backed=True,
    )
