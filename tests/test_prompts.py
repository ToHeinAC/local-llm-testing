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


def test_presets_include_permutation_and_streaming_questions():
    texts = list(PRESET_PROMPTS.values())
    assert any("permutations of {1,…,12}" in t and "Catalan" in t for t in texts)
    assert any("{1, 2, 3, 4}" in t and "fixed points" in t for t in texts)
    assert any("asyncio" in t and "Hypothesis" in t and "31 s late" in t for t in texts)


def test_presets_leak_no_answer_hints():
    """Hints live in docs/preset-hints.md, never in the prompt itself."""
    leaks = ("erdős", "erdos", "szekeres", "watermark =", "δ²", "21978", "boolos")
    for text in PRESET_PROMPTS.values():
        for leak in leaks:
            assert leak not in text.lower()


def test_hints_doc_covers_every_preset():
    from pathlib import Path

    doc = (Path(__file__).parent.parent / "docs" / "preset-hints.md").read_text()
    for label in PRESET_PROMPTS:
        assert f"## {label}" in doc


def test_presets_include_logic_grid_puzzle_without_its_answer():
    from llm_bench.logic_puzzle import CLUES

    text = PRESET_PROMPTS["Logic: Kartografen-Gilde grid (DE)"]
    assert all(f"{n}. {clue}" in text for n, (clue, _) in enumerate(CLUES, 1))
    assert text.endswith("S1: <Beruf-Werte von Platz 1 bis 4>")
    assert "Gerber,Schmied,Weber,Bader" not in text
