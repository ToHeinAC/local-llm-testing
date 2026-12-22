"""The "Kartografen-Gilde" logic grid puzzle: four places, four categories.

One source for two uses: the throughput preset (prompts.py) shows the whole
puzzle, tool challenge #21 hands the same clues out through tools.
Every clue is a (German text, predicate) pair, so tests can solve the puzzle
by brute force and the challenge's mock can check an arrangement.
"""
from __future__ import annotations

from itertools import permutations
from typing import Callable, Iterator

CATEGORIES: dict[str, list[str]] = {
    "Beruf": ["Schmied", "Weber", "Bader", "Gerber"],
    "Tier": ["Falke", "Dachs", "Otter", "Luchs"],
    "Getränk": ["Met", "Most", "Molke", "Sud"],
    "Baum": ["Erle", "Linde", "Birke", "Ulme"],
}
Places = dict[str, int]                 # value -> place 1..4
Clue = tuple[str, Callable[[Places], bool]]


def _next(a: int, b: int) -> bool:
    return abs(a - b) == 1


_ONE = "Genau eine der beiden Aussagen ist wahr: "
_ANY = "Mindestens eine der beiden Aussagen ist wahr: "

CLUES: list[Clue] = [
    (_ONE + "(i) [Tier: Falke] steht direkt links von [Beruf: Schmied]; "
     "(ii) [Baum: Birke] steht direkt links von [Getränk: Most].",
     lambda p: (p["Falke"] + 1 == p["Schmied"]) != (p["Birke"] + 1 == p["Most"])),
    ("[Beruf: Schmied] steht strikt zwischen [Baum: Ulme] und [Tier: Falke] "
     "(Reihenfolge der beiden anderen unbekannt).",
     lambda p: p["Ulme"] < p["Schmied"] < p["Falke"] or p["Falke"] < p["Schmied"] < p["Ulme"]),
    (_ANY + "(i) [Baum: Birke] steht direkt links von [Tier: Dachs]; "
     "(ii) [Tier: Falke] steht irgendwo links von [Baum: Linde].",
     lambda p: p["Birke"] + 1 == p["Dachs"] or p["Falke"] < p["Linde"]),
    (_ONE + "(i) [Beruf: Bader] und [Getränk: Molke] stehen auf direkt benachbarten Plätzen; "
     "(ii) [Beruf: Bader] und [Baum: Ulme] stehen auf direkt benachbarten Plätzen.",
     lambda p: _next(p["Bader"], p["Molke"]) != _next(p["Bader"], p["Ulme"])),
    ("Falls gilt: [Baum: Erle] steht irgendwo links von [Beruf: Bader], dann gilt auch: "
     "[Getränk: Sud] und [Baum: Erle] stehen auf direkt benachbarten Plätzen.",
     lambda p: p["Erle"] >= p["Bader"] or _next(p["Sud"], p["Erle"])),
    (_ONE + "(i) [Getränk: Most] steht direkt links von [Beruf: Weber]; "
     "(ii) [Baum: Linde] steht direkt links von [Beruf: Gerber].",
     lambda p: (p["Most"] + 1 == p["Weber"]) != (p["Linde"] + 1 == p["Gerber"])),
    (_ANY + "(i) [Beruf: Gerber] steht irgendwo links von [Getränk: Sud]; "
     "(ii) [Baum: Birke] und [Beruf: Weber] stehen auf demselben Platz.",
     lambda p: p["Gerber"] < p["Sud"] or p["Birke"] == p["Weber"]),
    (_ONE + "(i) [Getränk: Most] steht direkt links von [Beruf: Bader]; "
     "(ii) [Baum: Ulme] und [Tier: Dachs] stehen auf demselben Platz.",
     lambda p: (p["Most"] + 1 == p["Bader"]) != (p["Ulme"] == p["Dachs"])),
    ("[Tier: Otter] und [Getränk: Sud] stehen nicht auf direkt benachbarten Plätzen.",
     lambda p: not _next(p["Otter"], p["Sud"])),
    (_ANY + "(i) [Getränk: Met] und [Beruf: Weber] stehen auf demselben Platz; "
     "(ii) [Beruf: Schmied] steht irgendwo links von [Baum: Linde].",
     lambda p: p["Met"] == p["Weber"] or p["Schmied"] < p["Linde"]),
    ("[Getränk: Most] und [Beruf: Schmied] stehen nicht auf direkt benachbarten Plätzen.",
     lambda p: not _next(p["Most"], p["Schmied"])),
    (_ONE + "(i) [Tier: Falke] und [Beruf: Gerber] stehen auf direkt benachbarten Plätzen; "
     "(ii) [Baum: Erle] und [Tier: Otter] stehen auf demselben Platz.",
     lambda p: _next(p["Falke"], p["Gerber"]) != (p["Erle"] == p["Otter"])),
]


def solutions(clues: list[Clue]) -> Iterator[dict[str, list[str]]]:
    """Every arrangement {category: values from place 1 to 4} that satisfies all clues."""
    rows = [[(perm, {v: i for i, v in enumerate(perm, 1)}) for perm in permutations(values)]
            for values in CATEGORIES.values()]
    for beruf, b in rows[0]:
        for tier, t in rows[1]:
            for drink, d in rows[2]:
                for baum, m in rows[3]:
                    places = {**b, **t, **d, **m}
                    if all(holds(places) for _, holds in clues):
                        yield dict(zip(CATEGORIES, map(list, (beruf, tier, drink, baum))))


PUZZLE_PROMPT = "\n".join([
    "Löse die folgenden verketteten Logikrätsel ohne Hilfsmittel (kein Code, keine Suche). "
    "Jede Stufe hat genau eine Lösung. Der Übergabewert einer Stufe wird in der nächsten Stufe "
    "gebraucht, die Stufen müssen daher der Reihe nach gelöst werden.",
    "",
    "### Stufe 1 von 1: Kartografen-Gilde",
    "",
    "Es gibt 4 Plätze, nummeriert von 1 (ganz links) bis 4 (ganz rechts). Jede der 4 Kategorien "
    "hat genau 4 Werte; jeder Wert gehört zu genau einem Platz, und auf jedem Platz steht pro "
    "Kategorie genau ein Wert (Permutation).",
    *[f"- {category}: {', '.join(values)}" for category, values in CATEGORIES.items()],
    "",
    "Hinweise (alle Hinweise sind wahr):",
    *[f"{n}. {text}" for n, (text, _) in enumerate(CLUES, 1)],
    "",
    "Gesucht: die Reihenfolge der Werte der Kategorie „Beruf“ von Platz 1 bis Platz 4.",
    "",
    "### Antwortformat (exakt einhalten)",
    "",
    "Gib als letzte Zeilen deiner Antwort genau diese Zeilen aus, Werte durch Komma getrennt, "
    "ohne Leerzeichen um die Kommas:",
    "",
    "S1: <Beruf-Werte von Platz 1 bis 4>",
])
