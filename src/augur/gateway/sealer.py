"""Atomic workspace sealer generating and refreshing Augur's blueprint.json and dossier.json."""

import contextlib
import os
import uuid
from pathlib import Path
from typing import Annotated, Final

from jezz.agents import DynamicGatePort, PolyglotSubprocessGateRunner, WorkspaceSandbox
from jezz.behaviors import build_greenfield_contract_first_graph
from jezz.codes import (
    CertificateOfOccupancy,
    CodePermit,
    GateAttestation,
    InspectionReport,
    build_workspace_inspector,
    compute_units_digest,
    discover_workspace_units,
    issue_certificate,
)
from jezz.codes.blueprint import BlueprintGraph, extract_blueprint
from jezz.codes.blueprint_lvs import verify_blueprint_lvs
from jezz.codes.polyglot_ir import InspectedUnit
from jezz.codes.smt import prove_workspace_contracts
from jezz.guards import (
    ContainedPath,
    IdentifierStr,
    InstanceGuard,
    jezz_callable,
    read_bounded_text,
)
from jezz.methodology import (
    DossierAuditReport,
    EngineeringDossier,
    EngineeringMandate,
    ModuleWriteScope,
    ProjectCharter,
    audit_pce_dossier,
)
from pydantic import Field

type GuardedGateRunner = Annotated[DynamicGatePort, InstanceGuard(DynamicGatePort)]
type SealedArtifactText = Annotated[str, Field(max_length=16_777_216)]

_MAX_SEALED_ARTIFACT_BYTES: Final[int] = 16_777_216
_EXPECTED_CHARTER_ID: Final[str] = "CHR-AUGUR-01"
_BLUEPRINT_TITLE: Final[str] = "futileandstupid/augur"
_SCOPE_IDS: Final[tuple[str, ...]] = (
    "scope_augur_domain",
    "scope_augur_sandbox",
    "scope_augur_connectors",
    "scope_augur_kernel",
    "scope_augur_compiler",
    "scope_augur_gateway",
)


@jezz_callable
def atomic_write_contained_text(
    target: ContainedPath,
    content: SealedArtifactText,
) -> None:
    """Write ``content`` via sibling temp file + fsync + ``os.replace`` inside ``target`` anchor."""
    parent_dir = target.resolved_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target.resolved_path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp"
    tmp_cp = ContainedPath.from_parts(parent_dir, tmp_name)
    try:
        with tmp_cp.resolved_path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_cp.resolved_path, target.resolved_path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_cp.resolved_path.unlink(missing_ok=True)
        raise


def _atomic_write_contained_bytes(target: ContainedPath, payload: bytes) -> None:
    parent_dir = target.resolved_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target.resolved_path.name}.{os.getpid()}.{uuid.uuid4().hex[:12]}.tmp"
    tmp_cp = ContainedPath.from_parts(parent_dir, tmp_name)
    try:
        with tmp_cp.resolved_path.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_cp.resolved_path, target.resolved_path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_cp.resolved_path.unlink(missing_ok=True)
        raise


def _snapshot_prior_bytes(target: ContainedPath) -> bytes | None:
    if not target.resolved_path.is_file():
        return None
    with target.resolved_path.open("rb") as handle:
        raw = handle.read(_MAX_SEALED_ARTIFACT_BYTES + 1)
    if len(raw) > _MAX_SEALED_ARTIFACT_BYTES:
        msg = (
            f"Existing '{target.relative_posix}' exceeds maximum snapshot size "
            f"({_MAX_SEALED_ARTIFACT_BYTES} bytes)."
        )
        raise ValueError(msg)
    return raw


def _rollback_blueprint_file(
    blueprint_path: ContainedPath,
    prior_bytes: bytes | None,
) -> None:
    if prior_bytes is None:
        blueprint_path.resolved_path.unlink(missing_ok=True)
    else:
        _atomic_write_contained_bytes(blueprint_path, prior_bytes)


def _write_sealed_pair_transactional(
    blueprint_path: ContainedPath,
    blueprint_text: str,
    dossier_path: ContainedPath,
    dossier_text: str,
) -> None:
    prior_bp_bytes = _snapshot_prior_bytes(blueprint_path)
    atomic_write_contained_text(blueprint_path, blueprint_text)
    try:
        atomic_write_contained_text(dossier_path, dossier_text)
    except BaseException as primary_exc:
        try:
            _rollback_blueprint_file(blueprint_path, prior_bp_bytes)
        except OSError as rollback_exc:
            rollback_exc.add_note(
                f"Blueprint rollback failed for '{blueprint_path.relative_posix}' "
                f"after dossier write failure: {primary_exc}"
            )
            raise rollback_exc from primary_exc
        raise


def _classify_scope_bucket(rel_path: str) -> str:
    if rel_path.startswith("src/augur/sandbox/") or rel_path == "tests/test_sandbox_firewall.py":
        return "scope_augur_sandbox"
    if (
        rel_path.startswith("src/augur/connectors/")
        or rel_path == "tests/test_capacities_connector.py"
    ):
        return "scope_augur_connectors"
    if rel_path.startswith("src/augur/kernel/") or rel_path == "tests/test_research_kernel.py":
        return "scope_augur_kernel"
    if rel_path.startswith("src/augur/compiler/") or rel_path in {
        "tests/test_compiler_and_correlator.py",
        "tests/test_crucible_corpus.py",
    }:
        return "scope_augur_compiler"
    if rel_path.startswith("src/augur/gateway/") or rel_path in {
        "tests/test_gateway_cli_and_mcp.py",
        "tests/test_quotes_and_citations.py",
    }:
        return "scope_augur_gateway"
    return "scope_augur_domain"


def _collect_scope_symbols(charter: ProjectCharter, scope_prefix: str) -> tuple[str, ...]:
    ordered: list[str] = []
    for mandate in charter.mandate_queue:
        for scope in mandate.write_scopes:
            if not scope.scope_id.startswith(scope_prefix):
                continue
            for sym in scope.contract_symbols:
                if sym not in ordered:
                    ordered.append(sym)
    return tuple(ordered)


def _build_consolidated_mandate(
    charter: ProjectCharter,
    units: tuple[InspectedUnit, ...],
) -> EngineeringMandate:
    buckets: dict[str, set[str]] = {sid: set() for sid in _SCOPE_IDS}
    for unit in units:
        buckets[_classify_scope_bucket(unit.file_path)].add(unit.file_path)

    active_ids = {sid for sid, owned in buckets.items() if owned}
    raw_deps: dict[str, frozenset[str]] = {
        "scope_augur_domain": frozenset(),
        "scope_augur_sandbox": frozenset({"scope_augur_domain"}),
        "scope_augur_connectors": frozenset({"scope_augur_domain"}),
        "scope_augur_kernel": frozenset({"scope_augur_domain"}),
        "scope_augur_compiler": frozenset({"scope_augur_domain", "scope_augur_kernel"}),
        "scope_augur_gateway": frozenset(
            {
                "scope_augur_domain",
                "scope_augur_connectors",
                "scope_augur_kernel",
                "scope_augur_compiler",
            }
        ),
    }
    scopes = tuple(
        ModuleWriteScope(
            scope_id=sid,
            owned_files=frozenset(buckets[sid]),
            contract_symbols=_collect_scope_symbols(charter, sid),
            depends_on=raw_deps[sid] & active_ids,
        )
        for sid in _SCOPE_IDS
        if sid in active_ids
    )
    invariants = tuple(inv for mandate in charter.mandate_queue for inv in mandate.invariants)
    return EngineeringMandate(
        mandate_id="MND-AUGUR-V040",
        title=charter.title,
        objective=charter.vision,
        invariants=invariants,
        write_scopes=scopes,
    )


def _run_verified_gates(
    resolved_root: Path,
    units: tuple[InspectedUnit, ...],
    gate_runner: DynamicGatePort | None,
) -> tuple[GateAttestation, ...]:
    active_runner: DynamicGatePort = (
        gate_runner
        if gate_runner is not None
        else PolyglotSubprocessGateRunner(timeout_sec=120.0, max_memory_kb=2_097_152)
    )
    sandbox = WorkspaceSandbox(resolved_root, frozenset(u.file_path for u in units))
    attestations = active_runner.run_gates(sandbox, units)
    if not attestations:
        msg = "Cannot seal Augur workspace: dynamic gate runner produced zero attestations."
        raise ValueError(msg)
    failed = [
        f"{att.tool_name}(exit={att.exit_code}): {att.summary[:200]}"
        for att in attestations
        if not att.passed
    ]
    if failed:
        joined = "; ".join(failed)
        msg = f"Cannot seal Augur workspace with failing verification gate(s): {joined}"
        raise ValueError(msg)
    return attestations


def _verify_and_issue_occupancy(
    resolved_root: Path,
    units: tuple[InspectedUnit, ...],
    permit: CodePermit,
    gate_runner: DynamicGatePort | None,
) -> tuple[InspectionReport, BlueprintGraph, CertificateOfOccupancy]:
    attestations = _run_verified_gates(resolved_root, units, gate_runner)
    inspector = build_workspace_inspector(resolved_root, units)
    final_rep = inspector.inspect_final(
        units,
        permit=permit,
        attestations=attestations,
    )
    if not final_rep.is_occupiable:
        tail = final_rep.to_markdown()[-1200:]
        msg = f"Cannot seal Augur workspace with RED_TAG violations:\n{tail}"
        raise ValueError(msg)

    bp = extract_blueprint(units, title=_BLUEPRINT_TITLE, profile=permit.profile)
    lvs_rep = verify_blueprint_lvs(bp, bp, units=units)
    if not lvs_rep.is_lvs_clean:
        msg = f"Blueprint LVS check failed:\n{lvs_rep.to_markdown()[:800]}"
        raise ValueError(msg)

    smt_rep = prove_workspace_contracts(units)
    if smt_rep.has_failures or smt_rep.proved_deductive_count < 1:
        msg = "Z3 SMT contract verification failed or lacked deductive proofs."
        raise ValueError(msg)

    cert = issue_certificate(
        final_rep,
        artifact_digest=compute_units_digest(units),
        blueprint_netlist_digest=bp.netlist_digest,
        smt_proof_digest=smt_rep.proof_digest,
        proved_deductive_count=smt_rep.proved_deductive_count,
    )
    return final_rep, bp, cert


@jezz_callable
def seal_augur_workspace(
    workspace_root: Path,
    *,
    output_dir: Path | None = None,
    charter_rel: IdentifierStr = ".jezz/charter.json",
    dossier_rel: IdentifierStr = "dossier.json",
    blueprint_rel: IdentifierStr = "blueprint.json",
    gate_runner: GuardedGateRunner | None = None,
) -> DossierAuditReport:
    """Extract blueprint.json and seal dossier.json atomically inside workspace_root."""
    resolved_root = workspace_root.resolve()
    out_anchor = (
        ContainedPath.from_parts(resolved_root, output_dir).resolved_path
        if output_dir is not None
        else resolved_root
    )
    charter_path = ContainedPath.from_parts(resolved_root, charter_rel)
    dossier_path = ContainedPath.from_parts(out_anchor, dossier_rel)
    blueprint_path = ContainedPath.from_parts(out_anchor, blueprint_rel)

    charter = ProjectCharter.model_validate_json(read_bounded_text(charter_path))
    if charter.charter_id != _EXPECTED_CHARTER_ID:
        msg = f"Invalid or unrecognized Augur charter_id '{charter.charter_id}' at '{charter_rel}'."
        raise ValueError(msg)

    units = discover_workspace_units(resolved_root)
    if not units:
        msg = f"No governed source units discovered under '{resolved_root}'."
        raise ValueError(msg)

    permit = CodePermit.full_book("PERMIT-AUGUR-V040")
    final_rep, bp, cert = _verify_and_issue_occupancy(resolved_root, units, permit, gate_runner)
    dossier = EngineeringDossier(
        mandate=_build_consolidated_mandate(charter, units),
        permit=permit,
        behavior_graph=build_greenfield_contract_first_graph(),
        mutated_files=frozenset(u.file_path for u in units),
        ratchet_scoped=False,
        require_smt_verification=True,
        target_blueprint=bp,
        inspection_report=final_rep,
        certificate=cert,
    )
    audit = audit_pce_dossier(dossier, units)
    if not audit.is_occupancy_sealed:
        msg = f"PCE dossier audit failed:\n{audit.to_markdown()[:800]}"
        raise ValueError(msg)

    _write_sealed_pair_transactional(
        blueprint_path,
        bp.model_dump_json(indent=2) + "\n",
        dossier_path,
        dossier.model_dump_json(indent=2) + "\n",
    )
    return audit
