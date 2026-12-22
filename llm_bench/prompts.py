from __future__ import annotations

from .logic_puzzle import PUZZLE_PROMPT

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
    "Logic: Kartografen-Gilde grid (DE)": PUZZLE_PROMPT,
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
    "Combinatorics: good permutations of 12": (
        "Let S be the set of all permutations of {1,…,12}. Call a permutation good if "
        "it has no three-term monotone subsequence (neither increasing nor decreasing) "
        "AND no fixed points. Determine |S_good| exactly. Then give a bijective or "
        "recursive argument for your count, and state the count's relation to Catalan "
        "numbers."
    ),
    "Combinatorics: fixed-point-free permutations of 4": (
        "How many permutations of {1, 2, 3, 4} have no fixed points and contain "
        "neither an increasing nor a decreasing subsequence of length 3? List every "
        "such permutation and prove that your list is complete."
    ),
    "Code: asyncio sensor windows with late events": (
        "Write a Python asyncio service that ingests a stream of (timestamp, sensor_id, "
        "value) tuples. Late events arrive up to 30 s out of order. It must emit exact "
        "per-sensor tumbling 10-second window means, plus a numerically stable running "
        "variance (Welford) that can be merged across shards (Chan et al.). "
        "Requirements:\n"
        "1. Watermarking with allowed lateness.\n"
        "2. Idempotent handling of duplicate events.\n"
        "3. Bounded memory.\n"
        "4. A property-based test (Hypothesis) proving that shard-merged variance "
        "equals single-pass variance within 1e-9 relative error.\n"
        "Then run a mental trace on a 12-event example with two duplicates and one "
        "event 31 s late, and show the exact emitted outputs."
    ),
}

# Ollama tags preselected in the sidebar when the daemon has them.
DEFAULT_OLLAMA_MODELS: tuple[str, ...] = ("qwen4:35b-a3b",)


def default_ollama_selection(available: list[str]) -> list[str]:
    return [tag for tag in DEFAULT_OLLAMA_MODELS if tag in available]
