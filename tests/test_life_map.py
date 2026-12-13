from datetime import datetime

from ai_engine.life_map.eval_cases import CASES, score_cases
from ai_engine.life_map.extractor import LifeEventExtractor, resolve_relative_date
from ai_engine.life_map.service import LifeMapService


class FakeClient:
    def __init__(self, payload):
        self.payload = payload

    def generate(self, _prompt):
        return self.payload


def test_relative_dates_use_reference_date_and_timezone():
    now = datetime(2025, 6, 10, 9, 0)
    assert resolve_relative_date("tomorrow", now) == "2025-06-11"
    assert resolve_relative_date("next Monday", now) == "2025-06-16"
    assert resolve_relative_date("2025-07-01", now) == "2025-07-01"


def test_extractor_rejects_unsupported_facts_and_keeps_evidence():
    client = FakeClient('[{"event_type":"exam","description":"an exam","event_date":"tomorrow","evidence":"exam is tomorrow","confidence":0.9},{"event_type":"job","description":"new job","evidence":"not in message","confidence":0.99}]')
    result = LifeEventExtractor(client=client).extract("My exam is tomorrow.", datetime(2025, 6, 10, 9, 0))
    assert len(result) == 1
    assert result[0].evidence == "exam is tomorrow"
    assert result[0].event_date == "2025-06-11"


def test_consent_gates_storage_and_crisis_bypasses_extraction(tmp_path):
    service = LifeMapService(str(tmp_path / "life.db"), extractor=LifeEventExtractor(FakeClient('[{"event_type":"exam","description":"exam","evidence":"exam is tomorrow","event_date":"tomorrow","confidence":0.9}]')))
    assert service.ingest_message("My exam is tomorrow", mood_score=-0.2)["status"] == "consent_required"
    service.set_consent(True)
    stored = service.ingest_message("My exam is tomorrow", mood_score=-0.2, observed_at=datetime(2025, 6, 10, 9, 0))
    assert stored["status"] == "stored"
    assert len(service.memories()) == 1
    crisis = service.ingest_message("I want to kill myself", mood_score=-0.95, is_crisis=True)
    assert crisis["status"] == "safety_bypassed"
    assert len(service.memories()) == 1


def test_hand_labelled_fixture_is_available():
    assert len(CASES) >= 4
    assert set(score_cases(LifeEventExtractor(client=FakeClient("[]")))) == {"extraction_accuracy", "evidence_accuracy", "date_resolution_accuracy"}


def test_deletion_invalidates_followup_and_memory_derivatives(tmp_path):
    service = LifeMapService(str(tmp_path / "life.db"), extractor=LifeEventExtractor(FakeClient('[{"event_type":"exam","description":"exam","evidence":"exam is tomorrow","event_date":"tomorrow","confidence":0.9}]')))
    service.set_consent(True)
    service.ingest_message("My exam is tomorrow", mood_score=0.1, observed_at=datetime(2025, 6, 10, 9, 0))
    event_id = service.memories()[0]["id"]
    service.store.cache(service.user_id, "summary", {"text": "exam"}, [event_id])
    assert service.delete_event(event_id)
    assert service.memories() == []
    assert service.due_followups("9999-01-01T00:00:00+00:00") == []
