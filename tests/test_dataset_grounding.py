"""Live checks against the fused MindMate-v1 Chroma store (no LLM required)."""

from __future__ import annotations

import os

import pytest

from ai_engine.retrieval import retrieve_examples

PERSIST = os.path.join(os.path.dirname(__file__), "..", "ai_engine", "chroma_db")


def _store():
    persist = os.path.abspath(PERSIST)
    if not os.path.isdir(persist):
        pytest.skip("chroma_db missing")
    from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores.chroma import Chroma
    import chromadb

    client = chromadb.PersistentClient(path=persist)
    names = [c.name for c in client.list_collections()]
    if "mindmate_collection" not in names:
        pytest.skip("mindmate_collection missing")
    emb = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return Chroma(
        client=client,
        embedding_function=emb,
        collection_name="mindmate_collection",
    )


def test_anxiety_sleep_retrieves_custom_qa():
    bundle = retrieve_examples(_store(), "I feel anxious and cannot sleep at all")
    assert bundle.used_dataset
    assert bundle.understanding.emotion == "anxiety"
    sources = {ex.source for ex in bundle.examples}
    assert "mentalchat16k" in sources
    assert all("User:" in ex.text or "Someone expressing" in ex.text for ex in bundle.examples)


def test_loneliness_can_use_go_emotions():
    bundle = retrieve_examples(_store(), "I am so lonely and empty inside")
    assert bundle.used_dataset
    sources = {ex.source for ex in bundle.examples}
    assert sources & {"go_emotions", "mentalchat16k"}


def test_relationship_conflict_retrieves_qa():
    bundle = retrieve_examples(
        _store(),
        "My partner and I keep fighting and I feel stuck",
        history_pairs=[("Things at home have been tense", "I'm here")],
    )
    assert bundle.used_dataset
    assert bundle.understanding.intent == "relationship"
    assert any("User:" in ex.text for ex in bundle.examples)


def test_identity_as_parent_can_hit_mh_conversations():
    bundle = retrieve_examples(
        _store(),
        "I love my family but I feel like I've lost my identity as a mom and wife",
    )
    # Best-effort: at least a fused-dataset hit, preferably mh_conversations.
    assert bundle.used_dataset
    sources = {ex.source for ex in bundle.examples}
    assert sources <= {"mentalchat16k", "go_emotions", "mental_health_conversations"}


def test_off_topic_coding_does_not_ground():
    bundle = retrieve_examples(_store(), "How do I train a neural network in pytorch?")
    assert bundle.understanding.off_topic is True
    assert bundle.used_dataset is False


def test_multiturn_query_stays_on_topic():
    history = [
        ("I haven't slept because of panic attacks", "That sounds exhausting."),
    ]
    bundle = retrieve_examples(
        _store(),
        "It's happening again tonight",
        history_pairs=history,
    )
    assert "earlier:" in bundle.understanding.search_query
    assert bundle.used_dataset
    blob = " ".join(ex.text.lower() for ex in bundle.examples)
    assert any(tok in blob for tok in ("sleep", "anxious", "anxiety", "panic", "night"))
