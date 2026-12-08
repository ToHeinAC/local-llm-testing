from __future__ import annotations

# Label -> prompt text. The first entry is the app's default.
PRESET_PROMPTS: dict[str, str] = {
    "Story: lighthouse keeper": "Write a detailed short story about a lighthouse keeper.",
    "Math: ABCDE x 4 = EDCBA": (
        "Solve: a 5-digit number ABCDE is multiplied by 4 and gives EDCBA. "
        "Find all solutions and prove uniqueness."
    ),
    "Logic: three gods (da/ja)": (
        "Three gods answer 'da'/'ja' truthfully, falsely or randomly. Design the minimum "
        "number of yes/no questions to identify them, and justify it."
    ),
}

# Ollama tags preselected in the sidebar when the daemon has them.
DEFAULT_OLLAMA_MODELS: tuple[str, ...] = ("qwen4:35b-a3b",)


def default_ollama_selection(available: list[str]) -> list[str]:
    return [tag for tag in DEFAULT_OLLAMA_MODELS if tag in available]
