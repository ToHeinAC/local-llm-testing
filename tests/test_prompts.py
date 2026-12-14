from llm_bench.prompts import (
    DEFAULT_OLLAMA_MODELS,
    PRESET_PROMPTS,
    default_ollama_selection,
)


def test_presets_include_reasoning_puzzles():
    texts = list(PRESET_PROMPTS.values())
    assert any("ABCDE" in t and "EDCBA" in t for t in texts)
    assert any("'da'/'ja'" in t for t in texts)


def test_first_preset_is_original_default():
    first = next(iter(PRESET_PROMPTS.values()))
    assert first.startswith("Write a detailed short story about a lighthouse keeper.")


def test_qwen4_is_default_ollama_model():
    assert "qwen4:35b-a3b" in DEFAULT_OLLAMA_MODELS


def test_default_selection_only_keeps_installed_tags():
    assert default_ollama_selection(["gemma4:e4b", "qwen4:35b-a3b"]) == ["qwen4:35b-a3b"]
    assert default_ollama_selection(["gemma4:e4b"]) == []


def test_presets_include_physics_derivations():
    texts = list(PRESET_PROMPTS.values())
    assert any("hoop" in t and "√(g/R)" in t for t in texts)
    assert any("δ(x − L/2)" in t and "second-order" in t for t in texts)


def test_presets_carry_no_formatting_instructions():
    """Answers are benchmarked as the models write them; display_math()
    makes them readable afterwards."""
    for text in PRESET_PROMPTS.values():
        assert "markdown" not in text.lower()
        assert "latex" not in text.lower()
        assert "streamlit" not in text.lower()


def test_presets_include_german_nuclear_law_question():
    texts = list(PRESET_PROMPTS.values())
    assert any(
        t.startswith(
            "Ist ein Fass mit 20g und 15g/300kg an Pu-239 ein Kernbrennstoff "
            "nach deutschem Recht?"
        )
        for t in texts
    )
