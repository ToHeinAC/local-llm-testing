from __future__ import annotations

# Appended to every preset so answers render cleanly in the GUI.
MARKDOWN_INSTRUCTION = (
    "\n\nYou must answer in polished markdown such that the answer is displayed "
    "nicely in the streamlit GUI. Write all math in LaTeX: inline math as $...$, "
    "display equations as $$...$$ on their own lines. Never use \\( \\) or "
    "\\[ \\] delimiters."
)

# Label -> prompt text. The first entry is the app's default.
_BASE_PROMPTS: dict[str, str] = {
    "Story: lighthouse keeper": "Write a detailed short story about a lighthouse keeper.",
    "Math: ABCDE x 4 = EDCBA": (
        "Solve: a 5-digit number ABCDE is multiplied by 4 and gives EDCBA. "
        "Find all solutions and prove uniqueness."
    ),
    "Logic: three gods (da/ja)": (
        "Three gods answer 'da'/'ja' truthfully, falsely or randomly. Design the minimum "
        "number of yes/no questions to identify them, and justify it."
    ),
    "Physics: bead on rotating hoop": (
        "A bead of mass m slides without friction on a circular wire hoop of radius R. "
        "The hoop rotates about its vertical diameter at constant angular velocity ω. "
        "Derive the Lagrangian and find all equilibrium positions as a function of ω. "
        "Determine their stability and the small-oscillation frequency about each stable "
        "one. Explain what happens at the critical ω = √(g/R)."
    ),
    "Physics: delta perturbation in square well": (
        "A particle in an infinite square well of width L (0 < x < L) has a small "
        "perturbation V(x) = V₀·δ(x − L/2) added. Compute the first-order energy shifts "
        "for all states n. Then compute the second-order correction to the ground state "
        "as an infinite series. Evaluate it numerically to three significant figures in "
        "units of V₀²·m·L²/ħ²."
    ),
    "Law: Pu-239 barrel as nuclear fuel (DE)": (
        "Ist ein Fass mit 20g und 15g/300kg an Pu-239 ein Kernbrennstoff nach "
        "deutschem Recht?"
    ),
}

PRESET_PROMPTS: dict[str, str] = {
    label: text + MARKDOWN_INSTRUCTION for label, text in _BASE_PROMPTS.items()
}

# Ollama tags preselected in the sidebar when the daemon has them.
DEFAULT_OLLAMA_MODELS: tuple[str, ...] = ("qwen4:35b-a3b",)


def default_ollama_selection(available: list[str]) -> list[str]:
    return [tag for tag in DEFAULT_OLLAMA_MODELS if tag in available]
