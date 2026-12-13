from ai_engine.retrieval import (
    RetrievedExample,
    diversify_hits,
    format_examples,
    format_history,
    infer_strategy_hint,
    retrieve_examples,
    understand_turn,
)


def test_understand_turn_detects_emotion_and_intent():
    u = understand_turn("I feel so anxious I cannot sleep")
    assert u.emotion == "anxiety"
    assert u.intent == "sleep"
    assert "anxious" in u.search_query.lower()
    assert u.off_topic is False


def test_understand_turn_uses_conversation_history():
    u = understand_turn(
        "It's still happening tonight",
        history_pairs=[("I haven't slept in days because of panic", "I'm here")],
    )
    assert "earlier:" in u.search_query
    assert "panic" in u.search_query.lower() or "slept" in u.search_query.lower()
    assert "anxiety" in u.emotions or u.intent == "sleep"


def test_off_topic_programming_is_flagged():
    u = understand_turn("How do I train a neural network in pytorch?")
    assert u.off_topic is True


def test_threshold_drops_weak_hits():
    class DummyStore:
        def similarity_search_with_score(self, _q, k=10):
            class D:
                page_content = "User: hi\nSupportive Response: hello"
                metadata = {"source": "go_emotions", "doc_type": "qa", "emotions": "", "record_id": "x"}
            return [(D(), 1.6)]

    bundle = retrieve_examples(DummyStore(), "I feel anxious", max_distance=1.05)
    assert bundle.used_dataset is False
    assert bundle.examples == []


def test_complete_examples_kept_and_diversified():
    def _hit(src, rid, dist, text=None):
        return RetrievedExample(
            text=text or "User: I feel sad\nSupportive Response: I'm here.",
            source=src,
            doc_type="qa",
            emotions="sadness",
            record_id=rid,
            distance=dist,
        )

    hits = [
        _hit("mentalchat16k", "a", 0.4),
        _hit("mentalchat16k", "b", 0.41),
        _hit("mentalchat16k", "c", 0.42),
        _hit("go_emotions", "d", 0.5),
    ]
    chosen = diversify_hits(hits, keep=3)
    sources = {h.source for h in chosen}
    assert "go_emotions" in sources
    assert len(chosen) == 3


def test_format_examples_uncertainty_when_empty():
    from ai_engine.retrieval import RetrievalBundle, TurnUnderstanding

    empty = RetrievalBundle(
        understanding=TurnUnderstanding("unspecified", [], "vent", "general", False, "q"),
        examples=[],
        used_dataset=False,
    )
    text = format_examples(empty)
    assert "none passed the relevance threshold" in text
    hist = format_history([("I feel sad", "I'm here")])
    assert "User: I feel sad" in hist
    assert "MindMate:" in hist


def test_strategy_hint_from_examples():
    ex = RetrievedExample(
        text="Try a slow breath and feel your feet on the floor to ground yourself.",
        source="mentalchat16k",
        doc_type="qa",
        emotions="",
        record_id="g",
        distance=0.4,
    )
    assert infer_strategy_hint([ex]) == "grounding"
