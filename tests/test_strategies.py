import pytest

from ai_engine.personalization.strategies import (
    STRATEGY_IDS,
    STRATEGIES,
    get_strategy,
    instruction_for,
    is_valid_strategy,
    label_for,
    why_for,
)


def test_four_strategies_are_defined():
    assert STRATEGY_IDS == [
        "validation",
        "reframing",
        "grounding",
        "psychoeducation",
    ]
    assert set(STRATEGIES) == set(STRATEGY_IDS)


def test_each_strategy_has_instruction_and_why():
    for sid in STRATEGY_IDS:
        assert instruction_for(sid)
        assert why_for(sid)
        assert label_for(sid)
        assert is_valid_strategy(sid)


def test_unknown_strategy_helpers():
    assert is_valid_strategy("hypnosis") is False
    assert label_for("hypnosis") == "Hypnosis"
    with pytest.raises(KeyError):
        get_strategy("hypnosis")
