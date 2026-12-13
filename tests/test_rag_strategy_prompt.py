from langchain_core.prompts import PromptTemplate

from ai_engine.rag_pipeline import apply_strategy_instruction, strategy_block


def test_empty_instruction_is_noop():
    assert strategy_block(None) == ""
    assert strategy_block("") == ""
    assert strategy_block("   ") == ""


def test_instruction_is_wrapped():
    block = strategy_block("Use VALIDATION.")
    assert "VALIDATION" in block
    assert "response strategy" in block.lower()


def test_apply_mutates_partial_and_can_reset():
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        partial_variables={"strategy_section": ""},
        template="{strategy_section}CTX:{context} Q:{question}",
    )
    apply_strategy_instruction(prompt, "Use GROUNDING.")
    rendered = prompt.format(context="docs", question="I feel panicky")
    assert "GROUNDING" in rendered
    assert "I feel panicky" in rendered
    apply_strategy_instruction(prompt, None)
    rendered = prompt.format(context="docs", question="I feel panicky")
    assert "GROUNDING" not in rendered


def test_apply_ignores_prompts_without_slot():
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="{context} {question}",
    )
    apply_strategy_instruction(prompt, "Use VALIDATION.")  # must not raise
