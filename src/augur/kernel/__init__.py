"""Public perimeter exports for ``augur.kernel`` research orchestrator and falsification lens."""

from augur.kernel.falsifier import (
    BoundedAuditSteps,
    ClaimAuditDecision,
    ClaimBatchSeq,
    PassageBatchSeq,
    apply_hearsay_disposition_guard,
    verify_dossier_claims,
)
from augur.kernel.orchestrator import (
    BoundedMaxSources,
    DraftCandidateClaim,
    DraftSynthesisOutput,
    GuardedCitationVerifier,
    ResearchRunConfig,
    ResearchRuntimeOptions,
    run_epistemic_research,
)
from augur.kernel.providers import (
    normalize_antigravity_cli_model_name,
    resolve_runtime_research_model,
)
from augur.kernel.quotes import (
    ArtifactBlobMap,
    BoundedBlobBytes,
    SourceMetadataSeq,
    canonicalize_quote_text,
    extract_canonical_identifiers,
    extract_inline_double_quotes,
    has_verified_primary_or_abstract_claim_span,
    is_secondary_direct_quote_claim,
    resolve_anchor_utf8_span,
    verify_claim_identifier_closure,
    verify_claim_verbatim_quotes,
)
from augur.kernel.search import (
    GuardedWebFetch,
    GuardedWebSearch,
    HybridWebSearchAdapter,
    SearchBackendFn,
)

__all__ = (
    "ArtifactBlobMap",
    "BoundedAuditSteps",
    "BoundedBlobBytes",
    "BoundedMaxSources",
    "ClaimAuditDecision",
    "ClaimBatchSeq",
    "DraftCandidateClaim",
    "DraftSynthesisOutput",
    "GuardedCitationVerifier",
    "GuardedWebFetch",
    "GuardedWebSearch",
    "HybridWebSearchAdapter",
    "PassageBatchSeq",
    "ResearchRunConfig",
    "ResearchRuntimeOptions",
    "SearchBackendFn",
    "SourceMetadataSeq",
    "apply_hearsay_disposition_guard",
    "canonicalize_quote_text",
    "extract_canonical_identifiers",
    "extract_inline_double_quotes",
    "has_verified_primary_or_abstract_claim_span",
    "is_secondary_direct_quote_claim",
    "normalize_antigravity_cli_model_name",
    "resolve_anchor_utf8_span",
    "resolve_runtime_research_model",
    "run_epistemic_research",
    "verify_claim_identifier_closure",
    "verify_claim_verbatim_quotes",
    "verify_dossier_claims",
)
