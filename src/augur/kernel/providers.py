"""Antigravity loopback and vault-backed Pydantic AI model resolution without env mutation."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Final

import icontract
from bedrock.domain import CredentialVaultUriRef
from jezz.agents.agy_model import (
    AgyTurnResult,
    AntigravityCliModel,
    AntigravityRunnerPort,
    GuardedAgyRunner,
    PromptBodyStr,
    SubprocessAntigravityRunner,
)
from jezz.agents.providers import GuardedProviderModel, infer_authenticated_model
from jezz.guards import FiniteFloat, IdentifierStr, jezz_callable
from jezz.secrets import GuardedSecretProvider, resolve_model_api_key
from pydantic import Field

from augur.domain import (
    BoundedAgentTurnTimeoutSec,
    clamp_agent_turn_timeout_sec,
    classify_model_family,
    is_antigravity_model_spec,
)

type _BoundedAgyTimeoutSec = Annotated[FiniteFloat, Field(gt=0.0, le=900.0)]

_MODEL_SECRET_REASON: Final[str] = "augur research kernel resolving provider API credential"
_DEFAULT_AGY_TURN_TIMEOUT_SEC: Final[int] = 240

AGY_CLI_MODEL_ALIASES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "gemini-3-flash": "Gemini Helium (Low)",
        "gemini-3.8-flash": "Gemini Helium (Low)",
        "gemini-2.5-flash": "Gemini Helium (Low)",
        "flash": "Gemini Helium (Low)",
        "flash-lite": "Gemini Helium (Low)",
        "flash_lite": "Gemini Helium (Low)",
        "helium-low": "Gemini Helium (Low)",
        "gemini-helium-low": "Gemini Helium (Low)",
        "helium-medium": "Gemini Helium (Medium)",
        "gemini-helium-medium": "Gemini Helium (Medium)",
        "helium": "Gemini Helium (High)",
        "gemini-helium": "Gemini Helium (High)",
        "helium-high": "Gemini Helium (High)",
        "gemini-helium-high": "Gemini Helium (High)",
        "helium-xhigh": "Gemini Helium (XHigh)",
        "gemini-helium-xhigh": "Gemini Helium (XHigh)",
        "neon-low": "Gemini Neon (Low)",
        "gemini-neon-low": "Gemini Neon (Low)",
        "neon-medium": "Gemini Neon (Medium)",
        "gemini-neon-medium": "Gemini Neon (Medium)",
        "neon": "Gemini Neon (High)",
        "gemini-neon": "Gemini Neon (High)",
        "neon-high": "Gemini Neon (High)",
        "gemini-neon-high": "Gemini Neon (High)",
        "pro": "Gemini Neon (High)",
        "gemini-3-pro": "Gemini Neon (High)",
        "gemini-3.8-pro": "Gemini Neon (High)",
        "gemini-2.5-pro": "Gemini Neon (High)",
        "neon-xhigh": "Gemini Neon (XHigh)",
        "gemini-neon-xhigh": "Gemini Neon (XHigh)",
        "carbon-low": "Gemini Carbon (Low)",
        "gemini-carbon-low": "Gemini Carbon (Low)",
        "carbon-medium": "Gemini Carbon (Medium)",
        "gemini-carbon-medium": "Gemini Carbon (Medium)",
        "carbon": "Gemini Carbon (High)",
        "gemini-carbon": "Gemini Carbon (High)",
        "carbon-high": "Gemini Carbon (High)",
        "gemini-carbon-high": "Gemini Carbon (High)",
        "hydrogen-low": "Gemini Hydrogen (Low)",
        "gemini-hydrogen-low": "Gemini Hydrogen (Low)",
        "hydrogen-medium": "Gemini Hydrogen (Medium)",
        "gemini-hydrogen-medium": "Gemini Hydrogen (Medium)",
        "hydrogen": "Gemini Hydrogen (High)",
        "gemini-hydrogen": "Gemini Hydrogen (High)",
        "hydrogen-high": "Gemini Hydrogen (High)",
        "gemini-hydrogen-high": "Gemini Hydrogen (High)",
        "hydrogen-xhigh": "Gemini Hydrogen (XHigh)",
        "gemini-hydrogen-xhigh": "Gemini Hydrogen (XHigh)",
        "argon-low": "Gemini Argon (Low)",
        "gemini-argon-low": "Gemini Argon (Low)",
        "argon-medium": "Gemini Argon (Medium)",
        "gemini-argon-medium": "Gemini Argon (Medium)",
        "argon": "Gemini Argon (High)",
        "gemini-argon": "Gemini Argon (High)",
        "argon-high": "Gemini Argon (High)",
        "gemini-argon-high": "Gemini Argon (High)",
        "orchestrator-neon": "Orchestrator (Neon)",
        "orchestrator-carbon": "Orchestrator (Carbon)",
    }
)


@icontract.ensure(lambda result: len(result) >= 1)
@jezz_callable
def normalize_antigravity_cli_model_name(agy_slug: IdentifierStr) -> IdentifierStr:
    """Translate space-free ``antigravity:*`` slugs onto ``agy`` CLI display model names."""
    cleaned = agy_slug.strip()
    return AGY_CLI_MODEL_ALIASES.get(cleaned.lower(), cleaned)


class _CanonicalAgyRunnerAdapter:
    """AntigravityRunnerPort wrapper translating space-free slugs to CLI display names."""

    def __init__(self, inner: GuardedAgyRunner) -> None:
        self._inner: AntigravityRunnerPort = inner

    @jezz_callable
    async def run_turn(
        self,
        agy_model: IdentifierStr,
        prompt: PromptBodyStr,
        *,
        conversation_id: IdentifierStr | None = None,
        timeout_sec: _BoundedAgyTimeoutSec = 240.0,
    ) -> AgyTurnResult:
        """Normalize ``agy_model`` to its CLI display name before delegating ``run_turn``."""
        canonical_model = normalize_antigravity_cli_model_name(agy_model)
        return await self._inner.run_turn(
            canonical_model,
            prompt,
            conversation_id=conversation_id,
            timeout_sec=timeout_sec,
        )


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
        active_runner: AntigravityRunnerPort = (
            agy_runner if agy_runner is not None else SubprocessAntigravityRunner()
        )
        return AntigravityCliModel(
            model_spec,
            runner=_CanonicalAgyRunnerAdapter(active_runner),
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
