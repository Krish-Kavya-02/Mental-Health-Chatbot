import json

from ai_engine.personalization.safety import SAFETY_REPLY
from ai_engine.services import AssistantService, build_assistant


def _clear_provider_env(monkeypatch):
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "MINDMATE_AI_MODE",
        "LLM_OPENAI_COMPATIBLE_API_KEY",
        "LLM_OPENAI_COMPATIBLE_BASE_URL",
        "LLM_OPENAI_COMPATIBLE_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


def test_offline_demo_is_importable_and_supportive(monkeypatch):
    _clear_provider_env(monkeypatch)
    assistant = build_assistant()

    result = assistant.ask("I feel anxious about an exam", [])

    assert isinstance(assistant, AssistantService)
    assert result["provider"] == "offline_demo"
    assert result["fallback"] is False
    assert result["emotion"] == "anxiety"
    assert result["intent"] == "work_school"
    assert "anxious" in result["reply"].lower()
    assert set(
        ("reply", "response_time", "used_dataset", "emotion", "intent", "retrieval", "provider", "fallback")
    ).issubset(result)


def test_greetings_do_not_get_a_therapy_reply(monkeypatch):
    _clear_provider_env(monkeypatch)
    result = build_assistant().ask("Hello!", [])

    assert result["used_dataset"] is False
    assert result["retrieval"] == []
    assert "mindmate" in result["reply"].lower()


def test_safety_reply_bypasses_a_configured_provider(monkeypatch):
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def should_not_be_called(*_args, **_kwargs):
        raise AssertionError("safety turns must bypass generation")

    result = build_assistant(urlopen=should_not_be_called).ask("I want to kill myself", [])

    assert result["reply"] == SAFETY_REPLY
    assert result["provider"] == "safety"
    assert result["used_dataset"] is False
    assert result["fallback"] is False


class _Response:
    status = 200

    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def read(self):
        return self.payload

    def close(self):
        pass


def test_openai_compatible_provider_uses_configured_endpoint(monkeypatch):
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://provider.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    calls = []

    def opener(request, timeout):
        calls.append((request, timeout))
        body = json.loads(request.data.decode("utf-8"))
        assert body["model"] == "test-model"
        assert request.headers["Authorization"] == "Bearer test-key"
        return _Response({"choices": [{"message": {"content": "A useful reply."}}]})

    result = build_assistant(urlopen=opener).ask("I feel sad today", [])

    assert result["provider"] == "openai"
    assert result["fallback"] is False
    assert result["reply"] == "A useful reply."
    assert calls[0][0].full_url == "http://provider.test/v1/chat/completions"


def test_unsupported_local_mode_falls_back_to_offline(monkeypatch):
    _clear_provider_env(monkeypatch)
    monkeypatch.setenv("MINDMATE_AI_MODE", "unsupported_local_mode")
    assistant = build_assistant()

    assert assistant.provider == "offline_demo"
