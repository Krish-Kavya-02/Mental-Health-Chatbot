from datetime import datetime

import pytest

from ai_engine.storage import LocalProfileStore, default_profile_path


def test_display_name_and_email_validation(tmp_path):
    store = LocalProfileStore(tmp_path / "profile.json")

    with pytest.raises(ValueError):
        store.save(" A ")
    with pytest.raises(ValueError):
        store.save("A", "not-an-email")

    profile = store.save("  Ada Lovelace  ", "  ada@example.com  ")
    assert profile.display_name == "Ada Lovelace"
    assert profile.email == "ada@example.com"


def test_save_load_and_clear(tmp_path):
    path = tmp_path / "nested" / "profile.json"
    store = LocalProfileStore(path)

    saved = store.save("Mind Mate")
    assert path.exists()
    assert saved.email == ""
    assert saved.onboarding_version == 1
    assert datetime.fromisoformat(saved.created_at)
    assert datetime.fromisoformat(saved.updated_at)

    loaded = store.load()
    assert loaded == saved

    store.clear()
    assert store.load() is None


def test_missing_and_corrupt_profiles_are_empty(tmp_path):
    path = tmp_path / "profile.json"
    store = LocalProfileStore(path)
    assert store.load() is None

    path.write_text("{not valid json", encoding="utf-8")
    assert store.load() is None


def test_default_profile_path_is_under_ai_engine_data():
    assert default_profile_path().parts[-3:] == ("ai_engine", "data", "profile.json")
