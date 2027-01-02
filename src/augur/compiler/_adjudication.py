"""Root-witness DAG contraction, Union-Find entity fusion, and cross-family adjudicators."""

import asyncio
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Final, Literal, Protocol, runtime_checkable

from jezz.agents.providers import GuardedProviderModel
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    IdentifierStr,
    LoopBudget,
    NonEmptyStr,
    jezz_callable,
)
from pydantic import BaseModel, Field
from pydantic_ai import Agent

from augur.domain import (
    ActorNode,
    BoundedAgentTurnTimeoutSec,
    ConfidenceScore,
    EdgeKind,
    GraphEdge,
    ReferentNode,
    StatementNode,
    clamp_agent_turn_timeout_sec,
    derive_graph_edge_id,
)
from augur.kernel import resolve_runtime_research_model

type StatementIdSeq = Annotated[Sequence[IdentifierStr], Field(max_length=4096)]
type CitationEdgePairSeq = Annotated[
    Sequence[tuple[IdentifierStr, IdentifierStr]],
    Field(max_length=16384),
]
type AdjudicationRelationLiteral = Literal[
    "corroborates",
    "rebuts_claim",
    "undercuts_warrant",
    "undermines_premise",
    "unrelated",
]

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9%<>-]+")
_ADJUDICATOR_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "from",
        "under",
        "while",
        "across",
        "into",
        "this",
        "have",
        "been",
        "their",
        "than",
    }
)
_PRIVATIONAL_POLARITY_MARKERS: Final[tuple[str, ...]] = (
    "do not ",
    "does not ",
    "did not ",
    "cannot ",
    "must not ",
    "shall not ",
    "no bright-line",
    "codifies no ",
    "codify no ",
    "neither ",
    "lacks ",
    "prohibit",
    "eliminated requirement",
    "eliminated the requirement",
    "remain redacted",
    "exempt from ",
)
_ADJUDICATOR_INSTRUCTIONS: Final[str] = (
    "You are an independent cross-family epistemic adjudicator correlating statements across "
    "distinct archived documents. Classify the directed epistemic relationship from statement_a "
    "to statement_b as 'corroborates', 'rebuts_claim', 'undercuts_warrant', "
    "'undermines_premise', or 'unrelated' with concise evidence-backed rationale."
)


class PairAdjudicationDecision(BaseModel):
    """Structured cross-document epistemic adjudication verdict between two StatementNodes."""

    model_config = STRICT_FROZEN_CONFIG

    relation: AdjudicationRelationLiteral
    rationale: NonEmptyStr


@runtime_checkable
class ClusterAdjudicatorPort(Protocol):
    """Pluggable cross-document statement-pair adjudicator (deterministic or PydanticAI)."""

    async def adjudicate_pair(
        self,
        statement_a: StatementNode,
        statement_b: StatementNode,
    ) -> PairAdjudicationDecision:
        """Classify directed cross-document relation from ``statement_a`` to ``statement_b``."""
        ...


def _reachable_from_seed(seed: str, adj: Mapping[str, set[str]]) -> frozenset[str]:
    visited: set[str] = {seed}
    stack: list[str] = [seed]
    budget = LoopBudget(max_steps=(len(adj) * 4) + 16)
    while stack:
        budget.tick()
        cur = stack.pop()
        for nxt in adj.get(cur, set()):
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return frozenset(visited)


@jezz_callable
def contract_root_witnesses(
    statement_ids: StatementIdSeq,
    citation_edges: CitationEdgePairSeq,
) -> tuple[IdentifierStr, ...]:
    """Contract DERIVES_FROM_OR_CITES paths to minimal independent root witnesses."""
    members = frozenset(s.strip() for s in statement_ids if s.strip())
    if not members:
        return ()
    raw_adj: dict[str, set[str]] = {m: set() for m in members}
    for src, dst in citation_edges:
        if src != dst:
            raw_adj.setdefault(src, set()).add(dst)
            raw_adj.setdefault(dst, set())

    reach_by_member = {m: _reachable_from_seed(m, raw_adj) & members for m in sorted(members)}
    root_reps: set[str] = set()
    for cand in sorted(members):
        upstream_members = reach_by_member[cand]
        has_strict_upstream = any(
            cand not in reach_by_member[other] for other in upstream_members if other != cand
        )
        if not has_strict_upstream:
            scc_peers = [p for p in upstream_members if cand in reach_by_member[p]]
            root_reps.add(min(scc_peers))
    return tuple(sorted(root_reps))


def _uf_find(parent: dict[str, str], item: str) -> str:
    root = item
    find_budget = LoopBudget(max_steps=len(parent) + 4)
    while parent[root] != root:
        find_budget.tick()
        root = parent[root]
    cur = item
    compress_budget = LoopBudget(max_steps=len(parent) + 4)
    while cur != root:
        compress_budget.tick()
        nxt = parent[cur]
        parent[cur] = root
        cur = nxt
    return root


def _uf_union(parent: dict[str, str], a: str, b: str) -> None:
    ra, rb = _uf_find(parent, a), _uf_find(parent, b)
    if ra != rb:
        canon, other = (ra, rb) if ra < rb else (rb, ra)
        parent[other] = canon


def _entity_match_keys(node: ActorNode | ReferentNode) -> tuple[str, ...]:
    keys: list[str] = []
    ext_list = node.external_ids if isinstance(node, ActorNode) else node.identifiers
    for ext in ext_list:
        keys.append(f"{node.kind}:ext:{ext.strip().lower()}")
    norm_name = re.sub(r"[^a-z0-9]+", " ", node.canonical_name.lower()).strip()
    if norm_name:
        keys.append(f"{node.kind}:name:{norm_name}")
    for alias in node.aliases:
        norm_alias = re.sub(r"[^a-z0-9]+", " ", alias.lower()).strip()
        if norm_alias:
            keys.append(f"{node.kind}:name:{norm_alias}")
    return tuple(keys)


@jezz_callable
def fuse_cross_document_entities(
    entities: Annotated[Sequence[ActorNode | ReferentNode], Field(max_length=4096)],
) -> tuple[tuple[GraphEdge, ...], tuple[tuple[IdentifierStr, IdentifierStr], ...]]:
    """Fuse co-referent Actor and Referent vertices across documents via SAME_ENTITY_AS."""
    sorted_ents = sorted(entities, key=lambda n: n.node_id)
    parent: dict[str, str] = {n.node_id: n.node_id for n in sorted_ents}
    doc_by_id = {n.node_id: n.doc_sha256 for n in sorted_ents}
    first_by_token: dict[str, str] = {}

    for ent in sorted_ents:
        for tok in _entity_match_keys(ent):
            prior = first_by_token.get(tok)
            if prior is None:
                first_by_token[tok] = ent.node_id
            else:
                _uf_union(parent, prior, ent.node_id)

    rep_pairs = tuple((n.node_id, _uf_find(parent, n.node_id)) for n in sorted_ents)
    edges: list[GraphEdge] = []
    for node_id, rep_id in rep_pairs:
        if rep_id != node_id and doc_by_id.get(rep_id) != doc_by_id.get(node_id):
            eid = derive_graph_edge_id(
                source_id=node_id,
                target_id=rep_id,
                edge_kind=EdgeKind.SAME_ENTITY_AS,
                doc_sha256=None,
            )
            edges.append(
                GraphEdge(
                    edge_id=eid,
                    source_id=node_id,
                    target_id=rep_id,
                    edge_kind=EdgeKind.SAME_ENTITY_AS,
                    doc_sha256=None,
                )
            )
    return tuple(sorted(edges, key=lambda e: e.edge_id)), rep_pairs


def _significant_clause_tokens(clause: str) -> frozenset[str]:
    return frozenset(
        tok
        for tok in _TOKEN_RE.findall(clause.lower())
        if len(tok) >= 3 and tok not in _ADJUDICATOR_STOPWORDS
    )


def _is_statutory_no_bright_line(low: str) -> bool:
    if any(
        marker in low
        for marker in (
            "no bright-line",
            "no statutory bright-line",
            "codify no ",
            "codifies no ",
            "neither irc section",
            "lacks statutory",
            "absence of any statutory",
        )
    ):
        return True
    return "facts and circumstances" in low and ("bright-line" in low or "50%" in low)


def _is_informal_fifty_pct_warrant(low: str) -> bool:
    if _is_statutory_no_bright_line(low):
        return False
    return ("<50%" in low or "49%" in low) and any(
        w in low for w in ("informal", "shorthand", "rule of thumb", "safe harbor", "49%")
    )


def _has_disjoint_subject_contrast(low_a: str, low_b: str) -> bool:
    a_c4, b_c4 = "501(c)(4)" in low_a, "501(c)(4)" in low_b
    a_pac = "super pac" in low_a or "section 527" in low_a
    b_pac = "super pac" in low_b or "section 527" in low_b
    if (a_pac and not a_c4 and b_c4) or (b_pac and not b_c4 and a_c4):
        return True
    return ("schedule b" in low_a) != ("schedule b" in low_b)


def _effective_clause_polarity(stmt: StatementNode) -> Literal["affirmative", "negative"]:
    if stmt.polarity == "negative":
        return "negative"
    low = stmt.outline_clause.lower()
    if any(marker in low for marker in _PRIVATIONAL_POLARITY_MARKERS):
        return "negative"
    return "affirmative"


def _classify_statutory_or_form990_rule(
    low_a: str,
    low_b: str,
) -> PairAdjudicationDecision | None:
    if _is_statutory_no_bright_line(low_a) and _is_informal_fifty_pct_warrant(low_b):
        return PairAdjudicationDecision(
            relation="undercuts_warrant",
            rationale=(
                "Statutory analysis proves IRC Section 501(c)(4) codifies no bright-line "
                "50% threshold and applies a facts-and-circumstances test."
            ),
        )
    if _is_informal_fifty_pct_warrant(low_a) and _is_statutory_no_bright_line(low_b):
        return PairAdjudicationDecision(
            relation="unrelated",
            rationale="Reverse direction of statutory warrant undercut is non-corroborating.",
        )
    if _has_disjoint_subject_contrast(low_a, low_b):
        return PairAdjudicationDecision(
            relation="unrelated",
            rationale="Contrasting statutory entity subjects or Schedule B disclosure scopes.",
        )
    if (
        "do not publicly disclose" in low_a
        and "do not publicly disclose" in low_b
        and "form 990" in low_a
        and "form 990" in low_b
    ):
        return PairAdjudicationDecision(
            relation="corroborates",
            rationale="Independent documents corroborate Form 990 donor nondisclosure.",
        )
    return None


class DeterministicRuleClusterAdjudicator:
    """Deterministic cross-document statement-pair adjudicator for hermetic runs."""

    @jezz_callable
    def __init__(self, *, min_overlap_ratio: ConfidenceScore = 0.55) -> None:
        self._min_overlap_ratio: float = float(min_overlap_ratio)

    @jezz_callable
    async def adjudicate_pair(
        self,
        statement_a: StatementNode,
        statement_b: StatementNode,
    ) -> PairAdjudicationDecision:
        """Classify statutory warrant undercuts, rebuttals, and multi-source corroboration."""
        low_a, low_b = statement_a.outline_clause.lower(), statement_b.outline_clause.lower()
        rule_hit = _classify_statutory_or_form990_rule(low_a, low_b)
        if rule_hit is not None:
            return rule_hit

        toks_a = _significant_clause_tokens(statement_a.outline_clause)
        toks_b = _significant_clause_tokens(statement_b.outline_clause)
        overlap = toks_a & toks_b
        ratio = len(overlap) / max(1, min(len(toks_a), len(toks_b)))
        has_overlap = (len(overlap) >= 4 and ratio >= self._min_overlap_ratio) or (
            len(overlap) >= 3 and ratio >= 0.75
        )
        if has_overlap:
            if _effective_clause_polarity(statement_a) != _effective_clause_polarity(statement_b):
                return PairAdjudicationDecision(
                    relation="rebuts_claim",
                    rationale="Opposing polarity on aligned subject referents and metrics.",
                )
            return PairAdjudicationDecision(
                relation="corroborates",
                rationale="Aligned polarity and shared subject/metric tokens across documents.",
            )
        return PairAdjudicationDecision(
            relation="unrelated",
            rationale="Insufficient semantic overlap for cross-document adjudication.",
        )


def _format_pair_adjudication_prompt(
    stmt_a: StatementNode,
    stmt_b: StatementNode,
) -> str:
    hdr_a = f"statement_a (doc={stmt_a.doc_sha256}, polarity={stmt_a.polarity}):"
    hdr_b = f"statement_b (doc={stmt_b.doc_sha256}, polarity={stmt_b.polarity}):"
    return "\n".join([hdr_a, stmt_a.outline_clause, "", hdr_b, stmt_b.outline_clause])


class PydanticAiClusterAdjudicator:
    """Live cross-family PydanticAI adjudicator for cross-document statement pairs."""

    @jezz_callable
    def __init__(
        self,
        model_spec: IdentifierStr = "anthropic:claude-sonnet-4-6",
        *,
        runtime_model: GuardedProviderModel | None = None,
        agent_timeout_sec: BoundedAgentTurnTimeoutSec = 120,
    ) -> None:
        self._timeout_sec: int = clamp_agent_turn_timeout_sec(agent_timeout_sec)
        self._model: GuardedProviderModel = resolve_runtime_research_model(
            model_spec,
            injected_model=runtime_model,
            timeout_sec=self._timeout_sec,
        )
        self._agent: Agent[None, PairAdjudicationDecision] = Agent(
            self._model,
            output_type=PairAdjudicationDecision,
            instructions=_ADJUDICATOR_INSTRUCTIONS,
        )

    @jezz_callable
    async def adjudicate_pair(
        self,
        statement_a: StatementNode,
        statement_b: StatementNode,
    ) -> PairAdjudicationDecision:
        """Execute bounded LLM adjudication turn on a candidate cross-document pair."""
        prompt = _format_pair_adjudication_prompt(statement_a, statement_b)
        deadline_sec = float(self._timeout_sec)
        try:
            async with asyncio.timeout(deadline_sec):
                res = await self._agent.run(prompt)
        except TimeoutError as exc:
            detail = str(exc).strip()
            suffix = f": {detail}" if detail else ""
            msg = (
                f"PydanticAiClusterAdjudicator timed out after {deadline_sec:.1f}s "
                f"adjudicating ({statement_a.node_id} -> {statement_b.node_id}){suffix}"
            )
            raise TimeoutError(msg) from exc
        return res.output
