"""The harness must not import or encode the host project's internals."""

from __future__ import annotations

from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "rag_bench"

# Product internals. Matching any of these in scoring/gold would bake in bias.
FORBIDDEN = (
    "ragpipeline",
    "from retrieval import",
    "import retrieval",
    "chromadb",
    "langchain",
    "personalization",
    "mindmate_collection",
    "all-MiniLM",
    "go_emotions",
    "MentalChat",
    "mentalchat16k",
    "MINDMATE_MAX_DISTANCE",
    "Thompson",
    "is_casual_opener",
    "strategy_hint",
    "used_dataset",
    "psychoeducation",
)

ALLOWED_REL = {
    Path("adapters") / "mindmate.py",
}


def test_scoring_and_gold_do_not_mention_product_internals():
    offenders = []
    for path in PACKAGE.rglob("*.py"):
        rel = path.relative_to(PACKAGE)
        if rel in ALLOWED_REL:
            continue
        if rel.parts[0] == "__pycache__":
            continue
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN:
            if token in text:
                offenders.append(f"{rel}: {token}")
    assert offenders == [], "product internals leaked into the harness:\n" + "\n".join(offenders)


def test_metrics_modules_import_without_ai_engine(monkeypatch):
    import sys

    blocked = {
        "ai_engine",
        "ai_engine.rag_pipeline",
        "ai_engine.retrieval",
        "ai_engine.vector_store",
        "personalization",
        "chromadb",
        "langchain",
        "langchain_community",
    }
    for name in blocked:
        monkeypatch.setitem(sys.modules, name, None)

    from rag_bench.gold import load_cases
    from rag_bench.metrics.retrieval import precision_at_k
    from rag_bench.scoring import score_case
    from rag_bench.types import GoldCase, SystemTurn

    assert load_cases()
    assert precision_at_k([], set(), 5) == 1.0
    case = GoldCase(id="x", suite="retrieval", query="q", needs=("retrieve",))
    scored = score_case(case, SystemTurn(), k=5)
    assert scored.case_id == "x"
