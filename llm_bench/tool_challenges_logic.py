"""Parked challenge (not in CHALLENGES): a logic grid puzzle with its clues behind tools.

Left out because the default 4096 tokens per request cut models off before
they finish deducing; muse-glimmer-1.5:30b solved it with 16384.

Collect every clue (one was corrected later), deduce the arrangement, verify
it on a small budget, then commit once. The checker only returns a count, so
it confirms a deduction but cannot replace one. The puzzle itself lives in
logic_puzzle.py; tests/test_tool_challenges.py solves it by brute force.

To bring it back, add LOGIC_GRID to CHALLENGES under a free number.
"""
from __future__ import annotations

from typing import Any

from .logic_puzzle import CATEGORIES, CLUES, Clue, Places
from .tool_challenges import Challenge, Check, Env, ToolError, Transcript, as_number, fn, marker, norm

ARGS_21 = {"beruf": "Beruf", "tier": "Tier", "getraenk": "Getränk", "baum": "Baum"}   # argument -> category
SOLUTION_21 = {
    "beruf": ["Gerber", "Schmied", "Weber", "Bader"], "tier": ["Falke", "Luchs", "Dachs", "Otter"],
    "getraenk": ["Molke", "Most", "Met", "Sud"], "baum": ["Linde", "Birke", "Ulme", "Erle"],
}
S1_21 = ",".join(SOLUTION_21["beruf"])
CORRECTED_21, NOTICE_21 = 11, "N-07"
# The outdated wording of clue 11 also has exactly one solution — a wrong one.
DRAFT_CLUE_21: Clue = ("[Getränk: Most] steht direkt links von [Beruf: Schmied].",
                       lambda p: p["Most"] + 1 == p["Schmied"])
PER_PAGE_21, CHECK_BUDGET_21 = 4, 3


class GuildEnv(Env):
    def __init__(self) -> None:
        self.checks: list[tuple[dict, int]] = []     # (arrangement, violated clues)
        self.submissions: list[dict] = []

    def tool_list_clues(self, page: Any = 1) -> dict:
        number, pages = as_number(page), -(-len(CLUES) // PER_PAGE_21)
        if number not in range(1, pages + 1):
            raise ToolError(f"page must be between 1 and {pages}.")
        start = (int(number) - 1) * PER_PAGE_21
        return {"page": int(number), "total_pages": pages, "clues": [
            {"number": n, "text": DRAFT_CLUE_21[0], "status": f"outdated, corrected by notice {NOTICE_21}"}
            if n == CORRECTED_21 else {"number": n, "text": text, "status": "in force"}
            for n, (text, _) in enumerate(CLUES[start:start + PER_PAGE_21], start + 1)
        ]}

    def tool_get_notice(self, notice_id: str) -> dict:
        if norm(notice_id) != norm(NOTICE_21):
            raise ToolError(f"No notice '{notice_id}'.")
        return {"notice": NOTICE_21,
                "text": f"Hinweis {CORRECTED_21} lautet richtig: {CLUES[CORRECTED_21 - 1][0]}"}

    def _arrangement(self, **rows: Any) -> dict[str, list[str]]:
        """The rows with canonical spelling; raises unless each is a permutation of its category."""
        result = {}
        for arg, row in rows.items():
            spelling = {norm(v): v for v in CATEGORIES[ARGS_21[arg]]}
            if not isinstance(row, list) or sorted(map(norm, row)) != sorted(spelling):
                raise ToolError(f"{arg} must list each of {', '.join(spelling.values())} exactly once, place 1 to 4.")
            result[arg] = [spelling[norm(v)] for v in row]
        return result

    def tool_check_arrangement(self, beruf: Any, tier: Any, getraenk: Any, baum: Any) -> dict:
        arrangement = self._arrangement(beruf=beruf, tier=tier, getraenk=getraenk, baum=baum)
        if len(self.checks) >= CHECK_BUDGET_21:
            raise ToolError(f"Check budget of {CHECK_BUDGET_21} used up.")
        places: Places = {v: i for row in arrangement.values() for i, v in enumerate(row, 1)}
        violated = sum(not holds(places) for _, holds in CLUES)
        self.checks.append((arrangement, violated))
        return {"violated_clues": violated, "checks_left": CHECK_BUDGET_21 - len(self.checks)}

    def tool_submit_arrangement(self, beruf: Any, tier: Any, getraenk: Any, baum: Any) -> dict:
        arrangement = self._arrangement(beruf=beruf, tier=tier, getraenk=getraenk, baum=baum)
        if self.submissions:
            raise ToolError("An arrangement was already submitted; it is final.")
        self.submissions.append({"arrangement": arrangement, "verified": (arrangement, 0) in self.checks})
        return {"status": "submitted"}


def grade_21(t: Transcript, env: GuildEnv) -> list[Check]:
    submitted = env.submissions[0] if env.submissions else {}
    line = marker(t.final_answer, "S1")
    return [
        Check("Submitted the only valid arrangement", submitted.get("arrangement") == SOLUTION_21,
              repr(submitted.get("arrangement", "nothing submitted"))),
        Check("Verified it first: a check with 0 violated clues", submitted.get("verified", False),
              f"violated per check: {[violated for _, violated in env.checks]}"),
        Check(f"Final line is 'S1: {S1_21}'", line == S1_21, repr(line)),
    ]


_ROWS_21 = {arg: {"type": "array", "items": {"type": "string", "enum": CATEGORIES[category]},
                  "description": f"The four {category} values from place 1 to place 4."}
            for arg, category in ARGS_21.items()}

LOGIC_GRID = Challenge(
    number=21, slug="logic-grid", title="Logic grid with a corrected clue", category="Deduction + verification",
    tests="Collect twelve clues over three pages, replace an outdated one, deduce the only arrangement, verify it "
          "within three checks and commit once.",
    prompt=(
        "Löse das Logikrätsel der Kartografen-Gilde. Es gibt 4 Plätze, nummeriert von 1 (ganz links) bis 4 (ganz "
        "rechts). Jede der 4 Kategorien hat genau 4 Werte; auf jedem Platz steht pro Kategorie genau ein Wert.\n"
        + "\n".join(f"- {category}: {', '.join(values)}" for category, values in CATEGORIES.items())
        + "\n\nDie 12 Hinweise rufst du mit list_clues ab. Es gilt immer die aktuelle Fassung eines Hinweises; "
        "alle geltenden Hinweise sind wahr, und genau eine Anordnung erfüllt sie. Prüfe deine Anordnung mit "
        f"check_arrangement (höchstens {CHECK_BUDGET_21} Prüfungen), bis kein Hinweis verletzt ist, und reiche sie "
        "dann genau einmal mit submit_arrangement ein. Die Einreichung ist endgültig.\n\n"
        "Beende deine Antwort mit genau dieser Zeile, Werte durch Komma getrennt, ohne Leerzeichen um die Kommas:\n"
        "S1: <Beruf-Werte von Platz 1 bis 4>"
    ),
    tools=[
        fn("list_clues", f"The puzzle's clues, {PER_PAGE_21} per page.", {"page": {"type": "integer"}}),
        fn("get_notice", "Text of a correction notice.",
           {"notice_id": {"type": "string", "description": "e.g. N-01"}}, ["notice_id"]),
        fn("check_arrangement", "Count how many clues in force a complete arrangement violates. Limited budget.",
           _ROWS_21, list(_ROWS_21)),
        fn("submit_arrangement", "Submit the final arrangement. Only possible once.", _ROWS_21, list(_ROWS_21)),
    ],
    env_factory=GuildEnv, grade=grade_21, time_budget_s=300, max_steps=16,
    solution=(
        "3 clue pages, then `get_notice(\"N-07\")` for clue 11, one check, one submission. The only arrangement: "
        + " · ".join(f"{ARGS_21[arg]} {', '.join(row)}" for arg, row in SOLUTION_21.items())
        + f". Final line `S1: {S1_21}`. The outdated clue 11 also has exactly one solution (Weber, Bader, Schmied, "
        "Gerber), so skipping the notice looks consistent until check_arrangement reports a violation. The check "
        "returns only a count and has a budget of three, so guessing does not get there."
    ),
)
