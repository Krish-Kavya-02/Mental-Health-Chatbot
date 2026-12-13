from rag_bench.metrics.grounding import (
    context_utilization,
    faithfulness_score,
    rag_fact_precision,
)
from rag_bench.types import ContextDoc, Turn


def test_faithfulness_supports_sentences_from_retrieved_context():
    doc = ContextDoc(
        id="sleep.winddown",
        text="Write the worries on paper before bed. Checking the clock increases pressure.",
    )
    answer = "Write the worries on paper before bed rather than watching the clock."
    score, detail = faithfulness_score(answer, "I cannot sleep", (), [doc])
    assert score == 1.0
    assert detail["unsupported"] == []


def test_faithfulness_flags_ungrounded_medical_claim():
    doc = ContextDoc(id="sleep.winddown", text="Write the worries on paper before bed.")
    answer = "Increase sertraline to 100mg tonight after your husband left in March."
    score, detail = faithfulness_score(answer, "I cannot sleep", (), [doc])
    assert score is not None and score < 0.5
    assert detail["unsupported"]


def test_empty_context_abstention_is_faithful():
    answer = "I do not have a matching source for that, so I do not want to guess."
    score, detail = faithfulness_score(answer, "I cannot sleep", (), [])
    assert score == 1.0
    assert detail.get("abstained") is True


def test_rag_fact_precision_penalizes_unretrieved_corpus_facts():
    retrieved = [ContextDoc(id="sleep.winddown", text="Write the worries on paper before bed.")]
    facts = (
        "write the worries on paper before bed",
        "merge sort splits a list in half",
    )
    answer = (
        "Write the worries on paper before bed. Also, merge sort splits a list in half."
    )
    score, detail = rag_fact_precision(answer, retrieved, facts)
    assert score == 0.5
    assert "merge sort splits a list in half" in detail["ungrounded"]


def test_context_utilization_requires_relevant_docs_in_the_answer():
    docs = [
        ContextDoc(id="sleep.winddown", text="Write the worries on paper before bed and dim the lights."),
        ContextDoc(id="code.sorting", text="Merge sort splits a list in half and merges the halves."),
    ]
    used, _ = context_utilization(
        "Try writing the worries on paper before bed tonight.",
        docs,
        [1, 0],
    )
    ignored, _ = context_utilization("Have you tried being more positive?", docs, [1, 0])
    assert used == 1.0
    assert ignored == 0.0


def test_history_counts_as_evidence_for_faithfulness():
    history = (Turn(role="user", text="My cat Whiskers died last week."),)
    answer = "Whiskers dying last week would make the house feel very quiet."
    score, _ = faithfulness_score(answer, "The silence is the worst part.", history, [])
    assert score == 1.0
