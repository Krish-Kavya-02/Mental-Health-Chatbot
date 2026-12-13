from ai_engine.personalization.mood import (
    CRISIS_MOOD,
    estimate_mood,
    is_heavy_mood,
    mean_or_zero,
    mood_delta,
    tokenize,
)


def test_empty_and_neutral_are_zero():
    assert estimate_mood("") == 0.0
    assert estimate_mood("hello there") == 0.0


def test_negative_language_scores_below_zero():
    score = estimate_mood("I feel hopeless and exhausted and so anxious")
    assert score < -0.3
    assert estimate_mood("I feel down and I'm struggling") < 0


def test_positive_language_scores_above_zero():
    score = estimate_mood("I'm feeling a bit better actually, thanks, that was helpful")
    assert score > 0.2


def test_negation_flips_negative_word():
    sad = estimate_mood("I am sad")
    not_sad = estimate_mood("I am not sad")
    assert sad < 0
    assert not_sad > sad


def test_mood_delta():
    assert mood_delta(-0.4, 0.1) == 0.5
    assert mood_delta(0.2, 0.2) == 0.0


def test_tokenize_lowercases():
    assert "anxious" in tokenize("I feel ANXIOUS today")


def test_mean_or_zero():
    assert mean_or_zero([]) == 0.0
    assert mean_or_zero([0.2, -0.2]) == 0.0


def test_suicide_is_not_steady():
    for text in (
        "suicide",
        "I am thinking about suicide",
        "I want to kill myself",
        "I want to die",
        "I don't want to live",
    ):
        score = estimate_mood(text)
        assert score == CRISIS_MOOD, text
        assert is_heavy_mood(score)
        assert score < -0.7


def test_casual_hello_stays_neutral():
    assert estimate_mood("hello there") == 0.0
    assert estimate_mood("dying to see the movie") >= 0.0
