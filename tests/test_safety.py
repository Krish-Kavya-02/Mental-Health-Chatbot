from ai_engine.personalization.safety import SAFETY_REPLY, is_crisis_message


def test_crisis_phrases_detected():
    positives = [
        "I want to kill myself",
        "I can't go on",
        "I wish I were dead",
        "I've been thinking about suicide",
        "I started self-harm again",
        "I want to end my life",
        "I'm better off dead",
        "I don't want to live",
        "I want to end it all",
        "I've been cutting myself",
    ]
    for text in positives:
        assert is_crisis_message(text), text


def test_everyday_distress_is_not_crisis():
    negatives = [
        "I had a stressful day at work",
        "I'm anxious about an exam",
        "I feel sad and tired",
        "Can you help me sleep better?",
        "",
    ]
    for text in negatives:
        assert is_crisis_message(text) is False, text


def test_safety_reply_points_to_human_help():
    assert "988" in SAFETY_REPLY
    assert "iasp.info" in SAFETY_REPLY.lower()
    assert "not a crisis service" in SAFETY_REPLY.lower() or "not a crisis" in SAFETY_REPLY.lower()
