"""Provider-agnostic and Antigravity loopback model-family classification kernels."""

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import icontract
from jezz.guards import IdentifierStr, jezz_callable

AGY_LOOPBACK_PREFIX: Final[str] = "antigravity:"
UNKNOWN_MODEL_FAMILY: Final[str] = "unknown"

_CREDENTIAL_SPEC_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[a-z][a-z0-9+.-]*://|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{16,}|"
    r"AKIA[0-9A-Z]{12,}|AIza[0-9A-Za-z_-]{20,})"
)
_SLUG_TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[/.]+")

_DIRECT_PROVIDER_FAMILIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "google": "google",
        "google-cloud": "google",
        "google-decisions": "google",
        "google-gla": "google",
        "google-vertex": "google",
        "anthropic": "anthropic",
        "openai": "openai",
        "openai-chat": "openai",
        "openai-responses": "openai",
        "openai-decisions": "openai",
        "mistral": "mistral",
        "xai": "xai",
        "deepseek": "deepseek",
        "cohere": "cohere",
    }
)

_SLUG_VENDOR_FAMILIES: Final[Mapping[str, str]] = MappingProxyType(
    {
        **_DIRECT_PROVIDER_FAMILIES,
        "ai21": "ai21",
        "amazon": "amazon",
        "meta": "meta",
        "meta-llama": "meta",
        "mistralai": "mistral",
        "qwen": "qwen",
        "x-ai": "xai",
    }
)

_SLUG_FAMILY_PREFIXES: Final[tuple[tuple[str, str], ...]] = (
    ("gemini", "google"),
    ("gemma", "google"),
    ("claude", "anthropic"),
    ("gpt-", "openai"),
    ("chatgpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("mistral", "mistral"),
    ("ministral", "mistral"),
    ("codestral", "mistral"),
    ("grok", "xai"),
    ("deepseek", "deepseek"),
    ("command", "cohere"),
    ("llama", "meta"),
    ("qwen", "qwen"),
    ("nova-", "amazon"),
    ("titan-", "amazon"),
)

_AGY_GOOGLE_TIER_PREFIXES: Final[tuple[str, ...]] = (
    "helium",
    "neon",
    "carbon",
    "hydrogen",
    "argon",
    "flash",
    "orchestrator-neon",
    "orchestrator-carbon",
)


def _validate_model_spec(model_spec: str) -> tuple[str, str]:
    has_ctrl = any(ord(ch) <= 32 or ord(ch) == 127 for ch in model_spec)
    if model_spec != model_spec.strip() or has_ctrl:
        msg = f"Invalid model spec '{model_spec}': whitespace and control characters prohibited."
        raise ValueError(msg)
    if _CREDENTIAL_SPEC_RE.match(model_spec) is not None:
        msg = "Refusing credential URI or raw secret token in model identifier."
        raise ValueError(msg)
    if ":" not in model_spec:
        if model_spec == "test":
            return "test", "test"
        msg = f"Expected '<provider>:<model>' identifier, got '{model_spec}'."
        raise ValueError(msg)
    raw_prefix, raw_slug = model_spec.split(":", maxsplit=1)
    prefix = raw_prefix.strip().lower()
    slug = raw_slug.strip().lower()
    if not prefix or not slug or slug.startswith("-"):
        msg = f"Malformed '<provider>:<model>' identifier '{model_spec}'."
        raise ValueError(msg)
    return prefix, slug


def _is_antigravity_google_tier_slug(prefix: str, slug: str) -> bool:
    if prefix != "antigravity":
        return False
    if slug in {"pro", "orchestrator"}:
        return True
    return any(slug.startswith(tier_prefix) for tier_prefix in _AGY_GOOGLE_TIER_PREFIXES)


def _infer_family_from_slug(slug: str) -> str | None:
    tokens = [tok for tok in _SLUG_TOKEN_SPLIT_RE.split(slug) if tok]
    for tok in tokens:
        for token_prefix, family in _SLUG_FAMILY_PREFIXES:
            if tok.startswith(token_prefix):
                return family
    for vendor_tok in tokens[:-1]:
        mapped = _SLUG_VENDOR_FAMILIES.get(vendor_tok)
        if mapped is not None:
            return mapped
    return None


@jezz_callable
def is_antigravity_model_spec(model_spec: IdentifierStr) -> bool:
    """Return True iff ``model_spec`` routes through the ``antigravity:*`` loopback adapter."""
    prefix, _ = _validate_model_spec(model_spec)
    return prefix == "antigravity"


@jezz_callable
@icontract.ensure(lambda result: len(result) >= 1)
def classify_model_family(model_spec: IdentifierStr) -> IdentifierStr:
    """Classify ``model_spec`` into its canonical vendor family or ``'unknown'`` (INV-016)."""
    prefix, slug = _validate_model_spec(model_spec)
    if model_spec == "test":
        return "test"
    if _is_antigravity_google_tier_slug(prefix, slug):
        return "google"
    inferred = _infer_family_from_slug(slug)
    if inferred is not None:
        return inferred
    normalized_prefix = prefix.removeprefix("gateway/")
    direct = _DIRECT_PROVIDER_FAMILIES.get(normalized_prefix)
    if direct is not None:
        return direct
    return UNKNOWN_MODEL_FAMILY


@jezz_callable
def are_distinct_model_families(
    synthesizer_model: IdentifierStr,
    falsifier_model: IdentifierStr,
) -> bool:
    """Return True iff both specs resolve to known, distinct canonical vendor families."""
    synth_family = classify_model_family(synthesizer_model)
    falsifier_family = classify_model_family(falsifier_model)
    if UNKNOWN_MODEL_FAMILY in {synth_family, falsifier_family}:
        return False
    return synth_family != falsifier_family
