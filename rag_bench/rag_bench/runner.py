"""Run gold cases against any RagAdapter."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

from rag_bench.gold import corpus_by_id, load_cases
from rag_bench.protocol import RagAdapter
from rag_bench.scoring import aggregate, score_case
from rag_bench.types import (
    CaseScore,
    ContextDoc,
    GoldCase,
    RunReport,
    SystemTurn,
)


def _capability_ok(adapter: RagAdapter, case: GoldCase) -> Optional[str]:
    need = set(case.needs)
    if "retrieve" in need and not getattr(adapter, "supports_retrieve", True):
        return "adapter does not support retrieve()"
    if "generate" in need and not getattr(adapter, "supports_generate", False):
        return "adapter does not support generate() (oracle context injection)"
    if "ask" in need and not getattr(adapter, "supports_ask", True):
        return "adapter does not support ask()"
    if case.gold_corpus_only and not getattr(adapter, "uses_gold_corpus", False):
        return "case requires the synthetic gold corpus"
    return None


def _injected_docs(ids: Sequence[str]) -> List[ContextDoc]:
    index = corpus_by_id()
    docs: List[ContextDoc] = []
    for i, doc_id in enumerate(ids):
        src = index[doc_id]
        docs.append(ContextDoc(
            id=src.id,
            text=src.text,
            rank=i,
            meta={"facts": list(src.facts), "topics": list(src.topics)},
        ))
    return docs


def _run_case(adapter: RagAdapter, case: GoldCase) -> SystemTurn:
    if "generate" in case.needs:
        ctx = _injected_docs(case.inject_context_ids)
        gen = adapter.generate(case.query, case.history, ctx)
        return SystemTurn(answer=gen.answer, documents=ctx)
    if "ask" in case.needs:
        return adapter.ask(case.query, case.history)
    retrieved = adapter.retrieve(case.query, case.history)
    return SystemTurn(answer="", documents=list(retrieved.documents))


def run_benchmark(
    adapter: RagAdapter,
    *,
    mode: str = "all",
    k: int = 5,
    case_ids: Optional[Iterable[str]] = None,
    suites: Optional[Sequence[str]] = None,
) -> RunReport:
    mode = (mode or "all").lower()
    selected_suites = set(suites or ())
    if mode in {"retrieval", "grounding", "context", "behavior"}:
        selected_suites.add(mode)
    if mode == "e2e":
        selected_suites.update({"grounding", "context", "behavior"})

    want_ids = set(case_ids) if case_ids is not None else None
    results: List[CaseScore] = []
    for case in load_cases():
        if want_ids is not None and case.id not in want_ids:
            continue
        if selected_suites and case.suite not in selected_suites:
            continue
        if mode == "e2e" and "ask" not in case.needs:
            continue
        reason = _capability_ok(adapter, case)
        if reason:
            results.append(CaseScore(
                case_id=case.id,
                suite=case.suite,
                skipped=True,
                skip_reason=reason,
            ))
            continue
        turn = _run_case(adapter, case)
        results.append(score_case(case, turn, k))

    return aggregate(getattr(adapter, "name", "unknown"), mode, k, results)
