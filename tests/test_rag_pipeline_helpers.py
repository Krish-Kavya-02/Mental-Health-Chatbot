import os

from ai_engine.rag_pipeline import (
    _history_pairs,
    is_casual_opener,
    is_english,
    strategy_block,
)


def test_history_keeps_repeated_user_wording():
    history = [
        ("user", "I feel sad"),
        ("assistant", "I'm here"),
        ("user", "I feel sad"),
    ]
    pairs = _history_pairs(history, "I feel sad")
    assert pairs == [("I feel sad", "I'm here")]


def test_history_drops_trailing_unpaired_user():
    history = [
        ("user", "hello"),
        ("assistant", "hi"),
        ("user", "I feel anxious"),
    ]
    pairs = _history_pairs(history, "I feel anxious")
    assert pairs == [("hello", "hi")]


def test_history_skips_malformed_entries():
    history = [
        "nope",
        ("user",),
        ("user", "one"),
        ("assistant", "two"),
        ("system", "ignored"),
    ]
    assert _history_pairs(history, "x") == [("one", "two")]


def test_is_english_keeps_short_replies():
    assert is_english("ok") is True
    assert is_english("Hi") is True
    assert is_english("I'm here.") is True
    assert is_english("") is False


def test_is_english_detects_longer_non_english():
    french = (
        "Je suis vraiment desole que tu traverses une periode aussi difficile "
        "en ce moment et je veux t'ecouter avec beaucoup de douceur."
    )
    assert is_english(french) is False
    english = (
        "I'm really glad you told me about how heavy today has felt, "
        "and we can slow down together without rushing to fix it."
    )
    assert is_english(english) is True


def test_is_english_survives_detect_failure(monkeypatch):
    import ai_engine.rag_pipeline as rp

    def boom(_text):
        raise RuntimeError("detector down")

    monkeypatch.setattr(rp, "detect", boom)
    assert is_english("This is a reasonably long English sentence about feeling overwhelmed today.") is True


def test_strategy_block_roundtrip():
    assert "GROUNDING" in strategy_block(" Use GROUNDING. ")


def test_casual_openers_are_greetings():
    for text in ("hi", "Hi!", "hello", "hey there", "HI MIRA", "good morning", "thanks"):
        assert is_casual_opener(text), text


def test_real_feelings_are_not_casual_openers():
    for text in (
        "I feel anxious",
        "hi I have been so overwhelmed lately",
        "I'm not okay",
        "Can you help me sleep",
    ):
        assert is_casual_opener(text) is False, text
