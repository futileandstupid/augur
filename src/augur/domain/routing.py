"""Provider-agnostic and Antigravity loopback model-family classification kernels."""

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import icontract
from jezz.guards import IdentifierStr, jezz_callable

AGY_LOOPBACK_PREFIX: Final[str] = "antigravity:"

_CREDENTIAL_SPEC_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[a-z][a-z0-9+.-]*://|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{16,}|"
    r"AKIA[0-9A-Z]{12,}|AIza[0-9A-Za-z_-]{20,})"
)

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


def _infer_family_from_slug(slug: str) -> str | None:
    leaf = slug.rsplit("/", maxsplit=1)[-1]
    for token_prefix, family in _SLUG_FAMILY_PREFIXES:
        if leaf.startswith(token_prefix):
            return family
    vendor_head = slug.split("/", maxsplit=1)[0] if "/" in slug else ""
    if vendor_head in _DIRECT_PROVIDER_FAMILIES:
        return _DIRECT_PROVIDER_FAMILIES[vendor_head]
    return None


@jezz_callable
def is_antigravity_model_spec(model_spec: IdentifierStr) -> bool:
    """Return True iff ``model_spec`` routes through the ``antigravity:*`` loopback adapter."""
    prefix, _ = _validate_model_spec(model_spec)
    return prefix == "antigravity"


@jezz_callable
@icontract.ensure(lambda result: len(result) >= 1)
def classify_model_family(model_spec: IdentifierStr) -> IdentifierStr:
    """Classify ``model_spec`` into its canonical vendor model family (INV-003, INV-009, INV-011)."""
    prefix, slug = _validate_model_spec(model_spec)
    inferred = _infer_family_from_slug(slug)
    if inferred is not None:
        return inferred
    normalized_prefix = prefix.removeprefix("gateway/") if prefix.startswith("gateway/") else prefix
    direct = _DIRECT_PROVIDER_FAMILIES.get(normalized_prefix)
    if direct is not None:
        return direct
    return normalized_prefix


@jezz_callable
def are_distinct_model_families(
    synthesizer_model: IdentifierStr,
    falsifier_model: IdentifierStr,
) -> bool:
    """Return True iff ``synthesizer_model`` and ``falsifier_model`` come from distinct families."""
    return classify_model_family(synthesizer_model) != classify_model_family(falsifier_model)
