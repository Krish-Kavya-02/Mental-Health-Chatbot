import json

from langchain_core.documents import Document

from ai_engine.vector_store import (
    _as_emotion_list,
    _chunk_documents,
    _sanitize_metadata,
    record_to_document,
)


def test_emotion_list_normalizes_shapes():
    assert _as_emotion_list(None) == []
    assert _as_emotion_list("sadness, fear") == ["sadness", "fear"]
    assert _as_emotion_list(["anger", " ", "joy"]) == ["anger", "joy"]


def test_sanitize_metadata_drops_none_and_casts_bool():
    clean = _sanitize_metadata({
        "source": "go_emotions",
        "is_mental_health": True,
        "skip": None,
        "tags": ["a", "b"],
    })
    assert clean["is_mental_health"] == 1
    assert "skip" not in clean
    assert clean["tags"] == "['a', 'b']"


def test_record_to_document_qa_and_emotion():
    qa = record_to_document({
        "id": "q1",
        "source": "mentalchat16k",
        "doc_type": "qa",
        "text": "I feel overwhelmed.",
        "response": "That load sounds heavy.",
        "emotions": [],
        "is_mental_health": True,
    })
    assert qa is not None
    assert "User: I feel overwhelmed." in qa.page_content
    assert qa.metadata["doc_type"] == "qa"
    assert qa.metadata["is_mental_health"] == 1

    emo = record_to_document({
        "id": "e1",
        "source": "go_emotions",
        "doc_type": "emotion_insight",
        "text": "I don't know how to feel.",
        "response": "Confusion is allowed here.",
        "emotions": ["confusion"],
    })
    assert emo is not None
    assert "confusion" in emo.page_content
    assert "Helpful acknowledgment" in emo.page_content


def test_record_to_document_skips_empty():
    assert record_to_document({"text": "", "response": "", "doc_type": "qa"}) is None


def test_chunk_keeps_short_emotion_docs_whole():
    short = Document(
        page_content="Someone expressing sadness said: \"hi\"\nHelpful acknowledgment: I'm here.",
        metadata={"doc_type": "emotion_insight"},
    )
    long_qa = Document(
        page_content=("User: " + ("worry. " * 400) + "\nSupportive Response: rest."),
        metadata={"doc_type": "qa"},
    )
    chunked = _chunk_documents([short, long_qa])
    assert chunked[0] is short
    assert len(chunked) > 2


def test_load_documents_skips_bad_json(tmp_path, monkeypatch):
    import ai_engine.vector_store as vs

    data = tmp_path / "mini.jsonl"
    data.write_text(
        "\n".join([
            "{not json",
            json.dumps({
                "id": "ok",
                "source": "mentalchat16k",
                "doc_type": "qa",
                "text": "I feel stuck.",
                "response": "We can take this slowly.",
                "emotions": [],
            }),
            "[]",
        ]),
        encoding="utf-8",
    )
    monkeypatch.setattr(vs, "DATASET_PATH", str(data))
    monkeypatch.setattr(vs, "ensure_dataset", lambda: None)
    docs = vs.load_documents()
    assert len(docs) == 1
    assert "I feel stuck." in docs[0].page_content
