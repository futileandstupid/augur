"""Antigravity loopback and vault-backed Pydantic AI model resolution without env mutation."""

from typing import Final

from bedrock.domain import CredentialVaultUriRef
from jezz.agents.agy_model import AntigravityCliModel, GuardedAgyRunner
from jezz.agents.providers import GuardedProviderModel, infer_authenticated_model
from jezz.guards import IdentifierStr, jezz_callable
from jezz.secrets import GuardedSecretProvider, resolve_model_api_key

from augur.domain import (
    BoundedAgentTurnTimeoutSec,
    clamp_agent_turn_timeout_sec,
    classify_model_family,
    is_antigravity_model_spec,
)

_MODEL_SECRET_REASON: Final[str] = "augur research kernel resolving provider API credential"
_DEFAULT_AGY_TURN_TIMEOUT_SEC: Final[int] = 240


@jezz_callable
def resolve_runtime_research_model(
    model_spec: IdentifierStr,
    *,
    credential_ref: CredentialVaultUriRef | None = None,
    secret_provider: GuardedSecretProvider | None = None,
    agy_runner: GuardedAgyRunner | None = None,
    injected_model: GuardedProviderModel | None = None,
    timeout_sec: BoundedAgentTurnTimeoutSec = _DEFAULT_AGY_TURN_TIMEOUT_SEC,
) -> GuardedProviderModel:
    """Resolve ``antigravity:*`` or vault-authenticated provider ``Model`` without env mutation."""
    _ = classify_model_family(model_spec)
    clamped_timeout = clamp_agent_turn_timeout_sec(timeout_sec)
    if injected_model is not None:
        return injected_model
    if is_antigravity_model_spec(model_spec):
        return AntigravityCliModel(
            model_spec,
            runner=agy_runner,
            timeout_sec=float(clamped_timeout),
        )
    explicit_uri = credential_ref.uri if credential_ref is not None else None
    resolved_secret = resolve_model_api_key(
        model_spec,
        explicit_secret_uri=explicit_uri,
        provider=secret_provider,
        reason_override=_MODEL_SECRET_REASON,
    )
    return infer_authenticated_model(model_spec, api_key=resolved_secret)
