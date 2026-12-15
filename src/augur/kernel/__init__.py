"""Public perimeter exports for ``augur.kernel`` research orchestrator and falsification lens."""

from augur.kernel.falsifier import (
    BoundedAuditSteps,
    ClaimAuditDecision,
    ClaimBatchSeq,
    PassageBatchSeq,
    verify_dossier_claims,
)
from augur.kernel.orchestrator import (
    BoundedMaxSources,
    DraftSynthesisOutput,
    ResearchRunConfig,
    run_epistemic_research,
)
from augur.kernel.providers import resolve_runtime_research_model
from augur.kernel.search import (
    GuardedWebFetch,
    GuardedWebSearch,
    HybridWebSearchAdapter,
    SearchBackendFn,
)

__all__ = (
    "BoundedAuditSteps",
    "BoundedMaxSources",
    "ClaimAuditDecision",
    "ClaimBatchSeq",
    "DraftSynthesisOutput",
    "GuardedWebFetch",
    "GuardedWebSearch",
    "HybridWebSearchAdapter",
    "PassageBatchSeq",
    "ResearchRunConfig",
    "SearchBackendFn",
    "resolve_runtime_research_model",
    "run_epistemic_research",
    "verify_dossier_claims",
)
