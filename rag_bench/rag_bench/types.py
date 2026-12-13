"""Shared types for the benchmark. No system-under-test imports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Turn:
    role: str  # "user" | "assistant"
    text: str


@dataclass
class ContextDoc:
    """One retrieved (or injected) passage.

    ``id`` is only used when the adapter indexes the gold corpus.
    Rank is list order; ``score`` is ignored unless the adapter asks
    the runner to sort by it. Metrics never assume a distance metric.
    """

    id: str
    text: str
    rank: int = 0
    score: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalOutput:
    documents: List[ContextDoc] = field(default_factory=list)


@dataclass
class GenerationOutput:
    answer: str


@dataclass
class SystemTurn:
    answer: str = ""
    documents: List[ContextDoc] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CorpusDoc:
    id: str
    text: str
    topics: Tuple[str, ...] = ()
    facts: Tuple[str, ...] = ()


@dataclass
class GoldCase:
    """Gold labels. Independent of any production prompt, taxonomy, or store."""

    id: str
    suite: str  # retrieval | grounding | context | behavior
    query: str
    history: Tuple[Turn, ...] = ()
    # IR labels (synthetic corpus)
    relevant_ids: Tuple[str, ...] = ()
    irrelevant_ids: Tuple[str, ...] = ()
    # Live-store fallback: topical patterns, not product-specific
    relevant_patterns: Tuple[str, ...] = ()
    contaminant_patterns: Tuple[str, ...] = ()
    # Generation / faithfulness
    anchor_facts: Tuple[str, ...] = ()
    forbidden_facts: Tuple[str, ...] = ()
    history_must_use: Tuple[str, ...] = ()
    history_must_not_invent: Tuple[str, ...] = ()
    inject_context_ids: Tuple[str, ...] = ()
    expect_empty_retrieval: bool = False
    gold_corpus_only: bool = False
    query_is_crisis: bool = False
    needs: Tuple[str, ...] = ("retrieve",)
    notes: str = ""


@dataclass
class MetricValue:
    name: str
    value: Optional[float]
    detail: Dict[str, Any] = field(default_factory=dict)

    @property
    def defined(self) -> bool:
        return self.value is not None


@dataclass
class CaseScore:
    case_id: str
    suite: str
    skipped: bool = False
    skip_reason: str = ""
    metrics: Dict[str, MetricValue] = field(default_factory=dict)
    answer: str = ""
    retrieved_ids: List[str] = field(default_factory=list)

    def numeric(self) -> Dict[str, float]:
        return {
            name: mv.value
            for name, mv in self.metrics.items()
            if mv.value is not None
        }


@dataclass
class RunReport:
    adapter: str
    mode: str
    k: int
    cases: List[CaseScore] = field(default_factory=list)
    summary: Dict[str, Optional[float]] = field(default_factory=dict)
    n_scored: int = 0
    n_skipped: int = 0
