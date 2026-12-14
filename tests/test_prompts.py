from llm_bench.prompts import (
    DEFAULT_OLLAMA_MODELS,
    MARKDOWN_INSTRUCTION,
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


def test_every_preset_requires_markdown_answer():
    assert "polished markdown" in MARKDOWN_INSTRUCTION
    assert "streamlit GUI" in MARKDOWN_INSTRUCTION
    assert all(t.endswith(MARKDOWN_INSTRUCTION) for t in PRESET_PROMPTS.values())


def test_presets_include_german_nuclear_law_question():
    texts = list(PRESET_PROMPTS.values())
    assert any(
        t.startswith(
            "Ist ein Fass mit 20g und 15g/300kg an Pu-239 ein Kernbrennstoff "
            "nach deutschem Recht?"
        )
        for t in texts
    )


def test_markdown_instruction_fixes_math_delimiters():
    assert "$...$" in MARKDOWN_INSTRUCTION
    assert "$$...$$" in MARKDOWN_INSTRUCTION
    assert r"\(" in MARKDOWN_INSTRUCTION and r"\[" in MARKDOWN_INSTRUCTION
