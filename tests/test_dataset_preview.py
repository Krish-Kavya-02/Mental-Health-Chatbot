import json

from ai_engine.dataset_preview import load_corpus_preview, source_label


def test_missing_file_is_ok(tmp_path):
    preview = load_corpus_preview(str(tmp_path / "nope.jsonl"))
    assert preview["ok"] is False
    assert preview["n"] == 0
    assert preview["samples"] == {}


def test_preview_counts_and_skips_sensitive(tmp_path):
    path = tmp_path / "mini.jsonl"
    rows = [
        {
            "id": "a",
            "source": "mentalchat16k",
            "doc_type": "qa",
            "emotions": [],
            "text": "I feel overwhelmed by daily chores.",
            "response": "That load sounds heavy. We can take one small step.",
        },
        {
            "id": "b",
            "source": "go_emotions",
            "doc_type": "emotion_insight",
            "emotions": ["sadness"],
            "text": "I have a history of sexual abuse and cannot sleep.",
            "response": "I'm so sorry that happened.",
        },
        {
            "id": "c",
            "source": "go_emotions",
            "doc_type": "emotion_insight",
            "emotions": ["fear"],
            "text": "I get anxious leaving the house.",
            "response": "That anxiety is valid, and you don't have to rush.",
        },
        {
            "id": "d",
            "source": "mental_health_conversations",
            "doc_type": "qa",
            "emotions": "sadness",
            "text": "I feel lost in my identity lately.",
            "response": "This mentions suicide prevention as a hotline only.",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    preview = load_corpus_preview(str(path), samples_per_source=3)
    assert preview["ok"] is True
    assert preview["n"] == 4
    assert preview["sources"]["mentalchat16k"] == 1
    assert preview["sources"]["go_emotions"] == 2
    assert preview["doc_types"]["qa"] == 2
    go_ids = {rec["id"] for rec in preview["samples"].get("go_emotions", [])}
    assert "c" in go_ids
    assert "b" not in go_ids
    mh_ids = {
        rec["id"] for rec in preview["samples"].get("mental_health_conversations", [])
    }
    assert "d" not in mh_ids


def test_source_labels():
    assert "MentalChat" in source_label("mentalchat16k")
    assert source_label("mystery_src") == "Mystery Src"
