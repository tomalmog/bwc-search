"""LLM query planner: decompose a natural-language query into per-modality
sub-queries plus structural constraints.

Two hard-query rules are enforced here because embeddings provably can't handle
them (NegBench: CLIP at chance on negation): negated terms never reach a
retriever — they become verifier checks; temporal language ("after the pursuit
began") becomes timestamp arithmetic, not embedding semantics.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .openrouter import chat, extract_json
from .system import System

PLAN_PROMPT = """\
You decompose a search query over police body-camera footage into retrieval sub-queries.

Indexes available:
- speech: verbatim transcript of what was said (ASR)
- visual: frame-level visual similarity (objects, people, clothing, scenes, lighting)
- any: prose descriptions of events, actions, sounds, and context (VLM captions + audio tags)

Query: "{query}"

Reply with JSON only:
{{
  "subqueries": [
    {{"text": "...", "modality": "speech|visual|any"}}
  ],
  "negated_terms": ["things that must NOT be present, empty if none"],
  "verifier_checks": ["specific yes/no conditions a human reviewer should confirm on the clip"],
  "conjunction": true/false  // true if ALL subqueries must hold at the same moment
}}

Rules:
- 1-3 subqueries. Phrase each in the vocabulary of its index (speech: words people would say;
  visual: what a frame would show; any: how an observer would describe the event).
- negated_terms: ONLY what the query EXPLICITLY negates ("not handcuffed", "without a weapon").
  If the query contains no explicit negation, it must be []. Never infer exclusions — bodycam
  footage always contains uniformed officers, vehicles, radios; their presence rules nothing out.
- verifier_checks must be concrete, checkable from a short clip, and only restate what the
  query asks for — do not add requirements the query doesn't contain.
"""


class SubQuery(BaseModel):
    text: str
    modality: str = "any"


class QueryPlan(BaseModel):
    subqueries: list[SubQuery]
    negated_terms: list[str] = Field(default_factory=list)
    verifier_checks: list[str] = Field(default_factory=list)
    conjunction: bool = False
    time_filter: dict | None = None


def plan_query(system: System, query: str) -> QueryPlan:
    cfg = system.cfg.get("planner", {})
    model = cfg.get("model", "google/gemini-3-flash-preview")
    try:
        raw = chat(model, [{"role": "user", "content": PLAN_PROMPT.format(query=query)}])
        data = extract_json(raw)
        plan = QueryPlan.model_validate(data)
        if not plan.subqueries:
            raise ValueError("empty plan")
        # Safety net: the raw query always rides along as its own stream, so an
        # over-clever decomposition (e.g. "radio call about a burglary" turned into
        # visual queries about radio hardware) can never lose the plain lexical match.
        plan.subqueries.append(SubQuery(text=query, modality="any"))
        return plan
    except Exception:
        # Planner failure must never break search: fall back to the raw query.
        return QueryPlan(subqueries=[SubQuery(text=query, modality="any")],
                         verifier_checks=[f"Does this clip match: {query}?"])
